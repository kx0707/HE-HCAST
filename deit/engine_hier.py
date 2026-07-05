# Copyright (c) 2015-present, Facebook, Inc.
# All rights reserved.
"""
Train and eval functions used in main.py
"""
import math
import sys
from typing import Iterable, Optional

import torch

#from timm.data import Mixup
from timm.utils import accuracy, ModelEma
from mixup_hier import Mixup
from losses import DistillationLoss
import utils
import torch.nn.functional as F
from engine_hier_eval import (
    finalize_hierarchical_counts,
    load_inat_tree,
    update_hierarchical_counts,
)


def _unpack_three_outputs(model_outputs):
    if len(model_outputs) == 4:
        outputs, family_out, manu_out, hyp_outputs = model_outputs
    else:
        outputs, family_out, manu_out = model_outputs
        hyp_outputs = None
    return outputs, family_out, manu_out, hyp_outputs


def _compute_hyp_loss(criterion, samples, hyp_outputs, targets, family_targets, mf_targets):
    hyp_sploss = criterion(samples, hyp_outputs['species'], targets)
    hyp_fmloss = criterion(samples, hyp_outputs['family'], family_targets)
    hyp_mfloss = criterion(samples, hyp_outputs['order'], mf_targets)
    hyp_loss = hyp_sploss + hyp_fmloss + hyp_mfloss
    return hyp_sploss, hyp_fmloss, hyp_mfloss, hyp_loss

def train_one_epoch(model: torch.nn.Module, criterion: DistillationLoss,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, loss_scaler, max_norm: float = 0,
                    model_ema: Optional[ModelEma] = None, mixup_fn: Optional[Mixup] = None,
                    set_training_mode=True, args = None):
    model.train(set_training_mode)
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 10
    
    if args.globalkl:
        gk_criterion = torch.nn.KLDivLoss(reduction='batchmean') 

    if args.cosub:
        criterion = torch.nn.BCEWithLogitsLoss()
    
    if len(args.nb_classes) == 3:
        for samples, segments, targets, family_targets, mf_targets in metric_logger.log_every(data_loader, print_freq, header):
            samples = samples.to(device, non_blocking=True)
            segments = segments.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            family_targets = family_targets.to(device, non_blocking=True)
            mf_targets = mf_targets.to(device, non_blocking=True)
            
            if mixup_fn is not None:
                """
                targets before: Bx1 [3, 10, .. ]
                after funcion: BxN_Class [[0.0033, 0.0033, 0.0033, 0.456, ...]...]
                """
                samples, targets, family_targets, mf_targets = mixup_fn(samples, [targets, family_targets, mf_targets])
            if args.cosub:
                samples = torch.cat((samples,samples),dim=0)
                
            if args.bce_loss:
                targets = targets.gt(0.0).type(targets.dtype)
            
            with torch.cuda.amp.autocast():
                outputs, family_out, manu_out, hyp_outputs = _unpack_three_outputs(model(samples, segments))###
                if not args.cosub:
                    loss_species = criterion(samples, outputs, targets)
                    loss_family = criterion(samples, family_out, family_targets)
                    loss_manufacturer = criterion(samples, manu_out, mf_targets)
                    loss = loss_species + loss_family + loss_manufacturer
                    if args.globalkl:
                        all_outputs = torch.cat((manu_out, family_out, outputs), dim=1)
                        all_outputs = F.log_softmax(all_outputs, dim=1)

                        # For mixup/cutmix, targets are already soft labels with shape [B, C].
                        # For no-mix training, targets are class indices with shape [B],
                        # so we convert them to one-hot labels before concatenation.
                        if targets.dim() == 1:
                            mf_targets_for_gkl = F.one_hot(mf_targets.long(), num_classes=13).float()
                            family_targets_for_gkl = F.one_hot(family_targets.long(), num_classes=38).float()
                            targets_for_gkl = F.one_hot(targets.long(), num_classes=200).float()
                            all_targets = torch.cat(
                                (mf_targets_for_gkl, family_targets_for_gkl, targets_for_gkl),
                                dim=1
                            )
                        else:
                            all_targets = torch.cat((mf_targets, family_targets, targets), dim=1)
                        all_targets = F.normalize(all_targets, p=1, dim=1)
                        gk_loss = gk_criterion(all_outputs, all_targets)
                        loss = loss + gk_loss * args.gk_weight
                    if args.use_hyp_head and hyp_outputs is not None:
                        hyp_sploss, hyp_fmloss, hyp_mfloss, hyp_loss = _compute_hyp_loss(
                            criterion, samples, hyp_outputs, targets, family_targets, mf_targets)
                        loss = loss + args.lambda_hyp_head * hyp_loss
                else:
                    outputs = torch.split(outputs, outputs.shape[0]//2, dim=0)
                    loss = 0.25 * criterion(outputs[0], targets) 
                    loss = loss + 0.25 * criterion(outputs[1], targets) 
                    loss = loss + 0.25 * criterion(outputs[0], outputs[1].detach().sigmoid())
                    loss = loss + 0.25 * criterion(outputs[1], outputs[0].detach().sigmoid()) 

            loss_value = loss.item()

            if not math.isfinite(loss_value):
                print("Loss is {}, stopping training".format(loss_value))
                sys.exit(1)

            optimizer.zero_grad()

            # this attribute is added by timm on one optimizer (adahessian)
            is_second_order = hasattr(optimizer, 'is_second_order') and optimizer.is_second_order
            loss_scaler(loss, optimizer, clip_grad=max_norm,
                        parameters=model.parameters(), create_graph=is_second_order)

            torch.cuda.synchronize()
            if model_ema is not None:
                model_ema.update(model)

            #metric_logger.update(loss=loss_value)
            metric_logger.update(sp_loss=loss_species.item())
            metric_logger.update(fam_loss=loss_family.item())
            metric_logger.update(manu_loss=loss_manufacturer.item())
            if args.globalkl:
                metric_logger.update(gk_loss=gk_loss.item())
            if args.use_hyp_head and hyp_outputs is not None:
                metric_logger.update(hyp_sploss=hyp_sploss.item())
                metric_logger.update(hyp_fmloss=hyp_fmloss.item())
                metric_logger.update(hyp_mfloss=hyp_mfloss.item())
                metric_logger.update(hyp_loss=hyp_loss.item())
                metric_logger.update(lambda_hyp_head=args.lambda_hyp_head)
                metric_logger.update(hyp_dim=args.hyp_dim)
                metric_logger.update(hyp_c=args.hyp_c)
                metric_logger.update(hyp_tau=args.hyp_tau)
            metric_logger.update(lr=optimizer.param_groups[0]["lr"])



    
    elif len(args.nb_classes) == 2:
        for samples, segments, targets, family_targets in metric_logger.log_every(data_loader, print_freq, header):
            samples = samples.to(device, non_blocking=True)
            segments = segments.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            family_targets = family_targets.to(device, non_blocking=True)
            
            if mixup_fn is not None:
                """
                targets before: Bx1 [3, 10, .. ]
                after funcion: BxN_Class [[0.0033, 0.0033, 0.0033, 0.456, ...]...]
                """
                samples, targets, family_targets = mixup_fn(samples, [targets, family_targets])
            if args.cosub:
                samples = torch.cat((samples,samples),dim=0)
                
            if args.bce_loss:
                targets = targets.gt(0.0).type(targets.dtype)
            
            with torch.cuda.amp.autocast():
                outputs, family_out = model(samples, segments)###
                if not args.cosub:
                    loss_species = criterion(samples, outputs, targets)
                    loss_family = criterion(samples, family_out, family_targets)
                    loss = loss_species + loss_family 
                    if args.globalkl:
                        all_outputs = torch.cat((family_out, outputs), dim=1)
                        all_outputs = F.log_softmax(all_outputs, dim=1)
                        all_targets = torch.cat((family_targets, targets), dim=1)
                        all_targets = F.normalize(all_targets, p=1, dim=1)
                        gk_loss = gk_criterion(all_outputs, all_targets)
                        loss = loss + gk_loss * args.gk_weight

                else:
                    outputs = torch.split(outputs, outputs.shape[0]//2, dim=0)
                    loss = 0.25 * criterion(outputs[0], targets) 
                    loss = loss + 0.25 * criterion(outputs[1], targets) 
                    loss = loss + 0.25 * criterion(outputs[0], outputs[1].detach().sigmoid())
                    loss = loss + 0.25 * criterion(outputs[1], outputs[0].detach().sigmoid()) 

            loss_value = loss.item()

            if not math.isfinite(loss_value):
                print("Loss is {}, stopping training".format(loss_value))
                sys.exit(1)

            optimizer.zero_grad()

            # this attribute is added by timm on one optimizer (adahessian)
            is_second_order = hasattr(optimizer, 'is_second_order') and optimizer.is_second_order
            loss_scaler(loss, optimizer, clip_grad=max_norm,
                        parameters=model.parameters(), create_graph=is_second_order)

            torch.cuda.synchronize()
            if model_ema is not None:
                model_ema.update(model)

            #metric_logger.update(loss=loss_value)
            metric_logger.update(sp_loss=loss_species.item())
            metric_logger.update(fam_loss=loss_family.item())
            if args.globalkl:
                metric_logger.update(gk_loss=gk_loss.item())
            metric_logger.update(lr=optimizer.param_groups[0]["lr"])

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate(data_loader, model, device, nb_classes, dataset='AIR-SUPERPIXEL', breeds_sort=None, eval_hyp_head=False):
    criterion = torch.nn.CrossEntropyLoss()

    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test:'
    inat_trees = load_inat_tree(dataset)

    # switch to evaluation mode
    model.eval()

    if len(nb_classes) == 3:
        hier_counts = {'fpa': 0, 'valid_path': 0, 'total': 0}
        hyp_hier_counts = {'fpa': 0, 'valid_path': 0, 'total': 0}
        for images, segments, target, family_targets, mf_targets in metric_logger.log_every(data_loader, 10, header):
            images = images.to(device, non_blocking=True)
            segments = segments.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            family_targets = family_targets.to(device, non_blocking=True)
            mf_targets = mf_targets.to(device, non_blocking=True)

            # compute output
            with torch.cuda.amp.autocast():
                output, family_out, manu_out, hyp_outputs = _unpack_three_outputs(model(images, segments))
                loss_species = criterion(output, target)
                loss_family = criterion(family_out, family_targets)
                loss_manufacturer = criterion(manu_out, mf_targets)

            acc1, acc5 = accuracy(output, target, topk=(1, 5))
            family_acc1, family_acc5 = accuracy(family_out, family_targets, topk=(1, 5))
            manu_acc1, manu_acc5 = accuracy(manu_out, mf_targets, topk=(1, 5))

            batch_size = images.shape[0]
            if eval_hyp_head and hyp_outputs is not None:
                hyp_species_acc1, hyp_species_acc5 = accuracy(hyp_outputs['species'], target, topk=(1, 5))
                hyp_family_acc1, = accuracy(hyp_outputs['family'], family_targets, topk=(1,))
                hyp_order_acc1, = accuracy(hyp_outputs['order'], mf_targets, topk=(1,))
                metric_logger.meters['hyp_species_acc1'].update(hyp_species_acc1.item(), n=batch_size)
                metric_logger.meters['hyp_species_acc5'].update(hyp_species_acc5.item(), n=batch_size)
                metric_logger.meters['hyp_family_acc1'].update(hyp_family_acc1.item(), n=batch_size)
                metric_logger.meters['hyp_order_acc1'].update(hyp_order_acc1.item(), n=batch_size)

            metric_logger.update(sploss=loss_species.item())
            metric_logger.update(famloss=loss_family.item())
            metric_logger.update(manuloss=loss_manufacturer.item())
            metric_logger.meters['acc1'].update(acc1.item(), n=batch_size)
            metric_logger.meters['acc5'].update(acc5.item(), n=batch_size)
            metric_logger.meters['family_acc1'].update(family_acc1.item(), n=batch_size)
            metric_logger.meters['manu_acc1'].update(manu_acc1.item(), n=batch_size)

            pred = output.argmax(dim=1).cpu().numpy()
            target_np = target.cpu().numpy()
            family_pred = family_out.argmax(dim=1).cpu().numpy()
            family_np = family_targets.cpu().numpy()
            manu_pred = manu_out.argmax(dim=1).cpu().numpy()
            manu_np = mf_targets.cpu().numpy()
            for i in range(batch_size):
                update_hierarchical_counts(
                    hier_counts, dataset, pred[i], target_np[i], family_pred[i], family_np[i],
                    manu_pred[i], manu_np[i], inat_trees=inat_trees
                )
            if eval_hyp_head and hyp_outputs is not None:
                hyp_pred = hyp_outputs['species'].argmax(dim=1).cpu().numpy()
                hyp_family_pred = hyp_outputs['family'].argmax(dim=1).cpu().numpy()
                hyp_order_pred = hyp_outputs['order'].argmax(dim=1).cpu().numpy()
                for i in range(batch_size):
                    update_hierarchical_counts(
                        hyp_hier_counts, dataset, hyp_pred[i], target_np[i], hyp_family_pred[i], family_np[i],
                        hyp_order_pred[i], manu_np[i], inat_trees=inat_trees
                    )

        metric_logger.synchronize_between_processes()
        fpa, tice = finalize_hierarchical_counts(hier_counts)
        metric_logger.meters['fpa'].update(fpa)
        metric_logger.meters['tice'].update(tice)
        if eval_hyp_head and hyp_hier_counts['total'] > 0:
            hyp_fpa, hyp_tice = finalize_hierarchical_counts(hyp_hier_counts)
            metric_logger.meters['hyp_fpa'].update(hyp_fpa)
            metric_logger.meters['hyp_tice'].update(hyp_tice)
        print('* Acc@1 {top1.global_avg:.3f} Acc@5 {top5.global_avg:.3f} family@1 {familytop1.global_avg:.3f}'
            ' manu@1 {manutop1.global_avg:.3f} sploss {losses.global_avg:.3f} fmloss {fmlosses.global_avg:.3f} mfloss {mflosses.global_avg:.3f}'
            ' FPA: {fpa.global_avg:.3f} TICE: {tice.global_avg:.3f}'
            .format(top1=metric_logger.acc1, top5=metric_logger.acc5, losses=metric_logger.sploss, fmlosses=metric_logger.famloss, mflosses=metric_logger.manuloss,
                    familytop1=metric_logger.family_acc1, manutop1=metric_logger.manu_acc1,
                    fpa=metric_logger.fpa, tice=metric_logger.tice))
        if eval_hyp_head and 'hyp_species_acc1' in metric_logger.meters:
            print('* hyp_species_acc1 {hs1.global_avg:.3f} hyp_species_acc5 {hs5.global_avg:.3f}'
                  ' hyp_family_acc1 {hf1.global_avg:.3f} hyp_order_acc1 {ho1.global_avg:.3f}'
                  ' hyp_FPA: {hfpa.global_avg:.3f} hyp_TICE: {htice.global_avg:.3f}'
                  .format(hs1=metric_logger.hyp_species_acc1, hs5=metric_logger.hyp_species_acc5,
                          hf1=metric_logger.hyp_family_acc1, ho1=metric_logger.hyp_order_acc1,
                          hfpa=metric_logger.hyp_fpa, htice=metric_logger.hyp_tice))

    elif len(nb_classes) == 2:
        import json
        trees = json.load(open('data/'+breeds_sort + '_tree.json')) if breeds_sort is not None else None
        hier_counts = {'fpa': 0, 'valid_path': 0, 'total': 0}
        for images, segments, target, family_targets in metric_logger.log_every(data_loader, 10, header):
            images = images.to(device, non_blocking=True)
            segments = segments.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            family_targets = family_targets.to(device, non_blocking=True)

            # compute output
            with torch.cuda.amp.autocast():
                output, family_out = model(images, segments)
                loss_species = criterion(output, target)
                loss_family = criterion(family_out, family_targets)

            acc1, acc5 = accuracy(output, target, topk=(1, 5))
            family_acc1, family_acc5 = accuracy(family_out, family_targets, topk=(1, 5))

            batch_size = images.shape[0]
            metric_logger.update(sploss=loss_species.item())
            metric_logger.update(famloss=loss_family.item())
            metric_logger.meters['acc1'].update(acc1.item(), n=batch_size)
            metric_logger.meters['acc5'].update(acc5.item(), n=batch_size)
            metric_logger.meters['family_acc1'].update(family_acc1.item(), n=batch_size)

            pred = output.argmax(dim=1).cpu().numpy()
            target_np = target.cpu().numpy()
            family_pred = family_out.argmax(dim=1).cpu().numpy()
            family_np = family_targets.cpu().numpy()
            for i in range(batch_size):
                update_hierarchical_counts(
                    hier_counts, dataset, pred[i], target_np[i], family_pred[i], family_np[i],
                    breeds_trees=trees
                )

        metric_logger.synchronize_between_processes()
        fpa, tice = finalize_hierarchical_counts(hier_counts)
        metric_logger.meters['fpa'].update(fpa)
        metric_logger.meters['tice'].update(tice)
        print('* Acc@1 {top1.global_avg:.3f} Acc@5 {top5.global_avg:.3f} family@1 {familytop1.global_avg:.3f}'
            ' sploss {losses.global_avg:.3f} fmloss {fmlosses.global_avg:.3f}'
            ' FPA: {fpa.global_avg:.3f} TICE: {tice.global_avg:.3f}'
            .format(top1=metric_logger.acc1, top5=metric_logger.acc5, losses=metric_logger.sploss, fmlosses=metric_logger.famloss,
                    familytop1=metric_logger.family_acc1, fpa=metric_logger.fpa, tice=metric_logger.tice))

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}
