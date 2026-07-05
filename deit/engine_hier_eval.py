# Copyright (c) 2015-present, Facebook, Inc.
# All rights reserved.
"""
Train and eval functions used in main.py
"""
import math
import sys
from typing import Iterable, Optional

import torch

from timm.data import Mixup
from timm.utils import accuracy, ModelEma

from losses import DistillationLoss
import utils
import csv
import shutil
from birds_get_tree_target_2 import *
import json
import torch.nn.functional as F


def _unpack_three_outputs(model_outputs):
    if len(model_outputs) == 4:
        output, family_out, manu_out, hyp_outputs = model_outputs
    else:
        output, family_out, manu_out = model_outputs
        hyp_outputs = None
    return output, family_out, manu_out, hyp_outputs


def load_inat_tree(dataset):
    if 'INAT18' in dataset:
        return json.load(open('data/inat18_3tree.json'))
    if 'INAT21' in dataset:
        return json.load(open('data/inat21_3tree.json'))
    return None


def is_valid_hierarchy_path(dataset, pred, family_pred, manu_pred=None, inat_trees=None, breeds_trees=None):
    if 'AIR' in dataset:
        return [pred + 1, family_pred + 1, manu_pred + 1] in air_trees
    if 'BIRD' in dataset:
        return [pred + 1, manu_pred + 1, family_pred + 1] in birds_trees
    if 'INAT18' in dataset or 'INAT21' in dataset:
        return [pred, family_pred, manu_pred] in inat_trees
    if breeds_trees is not None:
        return [pred, family_pred] in breeds_trees
    return False


def update_hierarchical_counts(counts, dataset, pred, target, family_pred, family_target,
                               manu_pred=None, manu_target=None, inat_trees=None, breeds_trees=None):
    counts['total'] += 1
    if manu_pred is None:
        if pred == target and family_pred == family_target:
            counts['fpa'] += 1
    elif pred == target and family_pred == family_target and manu_pred == manu_target:
        counts['fpa'] += 1

    if is_valid_hierarchy_path(dataset, pred, family_pred, manu_pred, inat_trees, breeds_trees):
        counts['valid_path'] += 1


def finalize_hierarchical_counts(counts):
    if counts['total'] == 0:
        return 0.0, 0.0
    fpa = (counts['fpa'] / counts['total']) * 100.0
    tice = ((counts['total'] - counts['valid_path']) / counts['total']) * 100.0
    return fpa, tice

@torch.no_grad()
def evaluate_detail(data_loader, model, device, filename, nb_classes, dataset='AIR-SUPERPIXEL', breeds_sort=None, eval_hyp_head=False):
    criterion = torch.nn.CrossEntropyLoss()

    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test:'
    inat_trees = load_inat_tree(dataset)


    # switch to evaluation mode
    model.eval()
    results = []
    
    hier_counts = {'fpa': 0, 'valid_path': 0, 'total': 0}
    hyp_hier_counts = {'fpa': 0, 'valid_path': 0, 'total': 0}
    cum = 0
    
    if len(nb_classes) == 3:
        results.append(['m_gt', 'm_pred', 'f_gt', 'f_pred', 's_gt', 's_pred'])
        for images, segments, target, family_targets, mf_targets in metric_logger.log_every(data_loader, 1, header):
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

            _, pred = torch.max(output, 1)
            pred = pred.cpu().numpy()
            target = target.cpu().numpy()

            _, family_pred = torch.max(family_out, 1)
            family_pred = family_pred.cpu().numpy()
            family_targets = family_targets.cpu().numpy()

            _, manu_pred = torch.max(manu_out, 1)
            manu_pred = manu_pred.cpu().numpy()
            mf_targets = mf_targets.cpu().numpy()

            for i in range(batch_size):
                results.append([mf_targets[i], manu_pred[i], family_targets[i], family_pred[i], target[i], pred[i]])
                update_hierarchical_counts(
                    hier_counts, dataset, pred[i], target[i], family_pred[i], family_targets[i],
                    manu_pred[i], mf_targets[i], inat_trees=inat_trees
                )
            if eval_hyp_head and hyp_outputs is not None:
                hyp_pred = hyp_outputs['species'].argmax(dim=1).cpu().numpy()
                hyp_family_pred = hyp_outputs['family'].argmax(dim=1).cpu().numpy()
                hyp_order_pred = hyp_outputs['order'].argmax(dim=1).cpu().numpy()
                for i in range(batch_size):
                    update_hierarchical_counts(
                        hyp_hier_counts, dataset, hyp_pred[i], target[i], hyp_family_pred[i], family_targets[i],
                        hyp_order_pred[i], mf_targets[i], inat_trees=inat_trees
                    )
    
        # gather the stats from all processes
        metric_logger.synchronize_between_processes()
        print('* Acc@1 {top1.global_avg:.3f} Acc@5 {top5.global_avg:.3f} family@1 {familytop1.global_avg:.3f}' 
            ' manu@1 {manutop1.global_avg:.3f} sploss {losses.global_avg:.3f} fmloss {fmlosses.global_avg:.3f} mfloss {mflosses.global_avg:.3f}'
            .format(top1=metric_logger.acc1, top5=metric_logger.acc5, losses=metric_logger.sploss, fmlosses=metric_logger.famloss, mflosses=metric_logger.manuloss,
                    familytop1=metric_logger.family_acc1, manutop1=metric_logger.manu_acc1))
        if eval_hyp_head and 'hyp_species_acc1' in metric_logger.meters:
            print('* hyp_species_acc1 {hs1.global_avg:.3f} hyp_species_acc5 {hs5.global_avg:.3f}'
                  ' hyp_family_acc1 {hf1.global_avg:.3f} hyp_order_acc1 {ho1.global_avg:.3f}'
                  .format(hs1=metric_logger.hyp_species_acc1, hs5=metric_logger.hyp_species_acc5,
                          hf1=metric_logger.hyp_family_acc1, ho1=metric_logger.hyp_order_acc1))
    
    elif len(nb_classes) == 2:
        trees = json.load(open('data/'+breeds_sort + '_tree.json'))
        results.append(['f_gt', 'f_pred', 's_gt', 's_pred'])
        for images, segments, target, family_targets in metric_logger.log_every(data_loader, 1, header):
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

            _, pred = torch.max(output, 1)
            pred = pred.cpu().numpy()
            target = target.cpu().numpy()

            output = F.softmax(output, dim=1)
            _, family_pred = torch.max(family_out, 1)
            family_pred = family_pred.cpu().numpy()
            family_targets = family_targets.cpu().numpy()
            for i in range(batch_size):
                results.append([family_targets[i], family_pred[i], target[i], pred[i], output[i][target[i]].item()])
                update_hierarchical_counts(
                    hier_counts, dataset, pred[i], target[i], family_pred[i], family_targets[i],
                    breeds_trees=trees
                )

        
        # gather the stats from all processes
        metric_logger.synchronize_between_processes()
        print('* Acc@1 {top1.global_avg:.3f} Acc@5 {top5.global_avg:.3f} family@1 {familytop1.global_avg:.3f}' 
            ' sploss {losses.global_avg:.3f} fmloss {fmlosses.global_avg:.3f} '
            .format(top1=metric_logger.acc1, top5=metric_logger.acc5, losses=metric_logger.sploss, fmlosses=metric_logger.famloss,
                    familytop1=metric_logger.family_acc1))

    fpa, tice = finalize_hierarchical_counts(hier_counts)
    metric_logger.meters['fpa'].update(fpa)
    metric_logger.meters['tice'].update(tice)
    print(f"FPA: {fpa:.3f}% | TICE: {tice:.3f}% ")
    if eval_hyp_head and hyp_hier_counts['total'] > 0:
        hyp_fpa, hyp_tice = finalize_hierarchical_counts(hyp_hier_counts)
        metric_logger.meters['hyp_fpa'].update(hyp_fpa)
        metric_logger.meters['hyp_tice'].update(hyp_tice)
        print(f"hyp_FPA: {hyp_fpa:.3f}% | hyp_TICE: {hyp_tice:.3f}% ")

    with open(filename, 'w', newline='') as csvfile:
        csvwriter = csv.writer(csvfile, delimiter=',')
        csvwriter.writerows(results)
 
    
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


air_trees = [
[1, 1, 1],
[2, 2, 1],
[3, 3, 1],
[4, 3, 1],
[5, 3, 1],
[6, 3, 1],
[7, 4, 1],
[8, 4, 1],
[9, 5, 1],
[10, 5, 1],
[11, 5, 1],
[12, 5, 1],
[13, 6, 1],
[14, 7, 2],
[15, 8, 3],
[16, 9, 3],
[17, 10, 7],
[18, 10, 7],
[19, 11, 7],
[20, 12, 4],
[21, 13, 5],
[22, 14, 5],
[23, 15, 5],
[24, 16, 5],
[25, 16, 5],
[26, 16, 5],
[27, 16, 5],
[28, 16, 5],
[29, 16, 5],
[30, 16, 5],
[31, 16, 5],
[32, 17, 5],
[33, 17, 5],
[34, 17, 5],
[35, 17, 5],
[36, 18, 5],
[37, 18, 5],
[38, 19, 5],
[39, 19, 5],
[40, 19, 5],
[41, 20, 5],
[42, 20, 5],
[43, 21, 21],
[44, 22, 14],
[45, 23, 9],
[46, 24, 9],
[47, 25, 9],
[48, 25, 9],
[49, 26, 8],
[50, 27, 8],
[51, 28, 8],
[52, 28, 8],
[53, 29, 12],
[54, 29, 12],
[55, 30, 23],
[56, 31, 14],
[57, 32, 14],
[58, 33, 14],
[59, 34, 23],
[60, 35, 12],
[61, 36, 12],
[62, 37, 12],
[63, 38, 13],
[64, 39, 26],
[65, 40, 15],
[66, 41, 15],
[67, 41, 15],
[68, 41, 15],
[69, 42, 15],
[70, 42, 15],
[71, 43, 15],
[72, 44, 16],
[73, 45, 23],
[74, 46, 22],
[75, 47, 11],
[76, 48, 11],
[77, 49, 18],
[78, 50, 18],
[79, 51, 18],
[80, 52, 6],
[81, 53, 19],
[82, 53, 19],
[83, 54, 7],
[84, 55, 20],
[85, 56, 4],
[86, 57, 21],
[87, 58, 23],
[88, 59, 23],
[89, 59, 23],
[90, 60, 23],
[91, 61, 17],
[92, 62, 25],
[93, 63, 27],
[94, 64, 27],
[95, 65, 28],
[96, 66, 10],
[97, 67, 24],
[98, 68, 29],
[99, 69, 29],
[100, 70, 30]
]

birds_trees = [
[1,12,35],
[2,12,35],
[3,12,35],
[4,6,9],
[5,4,4],
[6,4,4],
[7,4,4],
[8,4,4],
[9,8,18],
[10,8,18],
[11,8,18],
[12,8,18],
[13,8,18],
[14,8,13],
[15,8,13],
[16,8,13],
[17,8,13],
[18,8,26],
[19,8,21],
[20,8,19],
[21,8,24],
[22,3,3],
[23,13,37],
[24,13,37],
[25,13,37],
[26,8,18],
[27,8,18],
[28,8,14],
[29,8,15],
[30,8,15],
[31,6,9],
[32,6,9],
[33,6,9],
[34,8,16],
[35,8,16],
[36,10,33],
[37,8,30],
[38,8,30],
[39,8,30],
[40,8,30],
[41,8,30],
[42,8,30],
[43,8,30],
[44,13,38],
[45,12,36],
[46,1,1],
[47,8,16],
[48,8,16],
[49,8,18],
[50,11,34],
[51,11,34],
[52,11,34],
[53,11,34],
[54,8,13],
[55,8,16],
[56,8,16],
[57,8,13],
[58,4,4],
[59,4,5],
[60,4,5],
[61,4,5],
[62,4,5],
[63,4,5],
[64,4,5],
[65,4,5],
[66,4,5],
[67,2,2],
[68,2,2],
[69,2,2],
[70,2,2],
[71,4,6],
[72,4,6],
[73,8,15],
[74,8,15],
[75,8,15],
[76,8,24],
[77,8,30],
[78,8,30],
[79,5,7],
[80,5,7],
[81,5,7],
[82,5,7],
[83,5,7],
[84,5,8],
[85,8,11],
[86,7,10],
[87,1,1],
[88,8,18],
[89,1,1],
[90,1,1],
[91,8,21],
[92,3,3],
[93,8,15],
[94,8,27],
[95,8,18],
[96,8,18],
[97,8,18],
[98,8,18],
[99,8,23],
[100,9,32],
[101,9,32],
[102,8,30],
[103,8,30],
[104,8,22],
[105,3,3],
[106,4,4],
[107,8,15],
[108,8,15],
[109,8,23],
[110,6,9],
[111,8,20],
[112,8,20],
[113,8,24],
[114,8,24],
[115,8,24],
[116,8,24],
[117,8,24],
[118,8,25],
[119,8,24],
[120,8,24],
[121,8,24],
[122,8,24],
[123,8,24],
[124,8,24],
[125,8,24],
[126,8,24],
[127,8,24],
[128,8,24],
[129,8,24],
[130,8,24],
[131,8,24],
[132,8,24],
[133,8,24],
[134,8,28],
[135,8,17],
[136,8,17],
[137,8,17],
[138,8,17],
[139,8,13],
[140,8,13],
[141,4,5],
[142,4,5],
[143,4,5],
[144,4,5],
[145,4,5],
[146,4,5],
[147,4,5],
[148,8,24],
[149,8,21],
[150,8,21],
[151,8,31],
[152,8,31],
[153,8,31],
[154,8,31],
[155,8,31],
[156,8,31],
[157,8,31],
[158,8,23],
[159,8,23],
[160,8,23],
[161,8,23],
[162,8,23],
[163,8,23],
[164,8,23],
[165,8,23],
[166,8,23],
[167,8,23],
[168,8,23],
[169,8,23],
[170,8,23],
[171,8,23],
[172,8,23],
[173,8,23],
[174,8,23],
[175,8,23],
[176,8,23],
[177,8,23],
[178,8,23],
[179,8,23],
[180,8,23],
[181,8,23],
[182,8,23],
[183,8,23],
[184,8,23],
[185,8,12],
[186,8,12],
[187,10,33],
[188,10,33],
[189,10,33],
[190,10,33],
[191,10,33],
[192,10,33],
[193,8,29],
[194,8,29],
[195,8,29],
[196,8,29],
[197,8,29],
[198,8,29],
[199,8,29],
[200,8,23]
]
