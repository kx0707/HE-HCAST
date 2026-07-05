# HE-HCAST Hyp Auxiliary ValFPA v1 Worklog

## Project Source And Path

- Source project: `/root/autodl-tmp/HCAST-valfpa-baseline`
- New project: `/root/autodl-tmp/HE-HCAST`
- `HCAST-main` and `HCAST-valfpa-baseline` are not modified.

## Data Protocol

- Dataset path: `/root/autodl-tmp/data/CUB_200_2011/images_split_valfpa`
- Split sizes: train / val / test = 5394 / 600 / 5794 image entries
- Each split contains 200 species class directories.
- The project keeps the HCAST-valFPA baseline protocol:
  - train on `train`
  - evaluate every epoch on `--eval-split val`
  - ordinary evaluate directly computes linear-head FPA/TICE
  - `best_fpa_checkpoint.pth` is selected by maximum validation linear FPA
  - `best_tice_checkpoint.pth` is selected by minimum validation linear TICE
  - final test detailed evaluation loads `best_fpa_checkpoint.pth`

## Checkpoint Selection

- `checkpoint.pth`: latest/final checkpoint.
- `best_checkpoint.pth`: best species Acc@1 from the original linear species head.
- `best_fpa_checkpoint.pth`: best validation FPA from original linear heads.
- `best_tice_checkpoint.pth`: best validation TICE from original linear heads.
- Hyperbolic metrics are observation-only and are not used for checkpoint selection.

## HE-HCAST Implementation

- Original linear heads are retained:
  - `self.head`
  - `self.family_head`
  - `self.manufacturer_head`
- Added a three-level Poincare prototype auxiliary branch:
  - species head consumes `out2` feature
  - family head consumes `out3` feature
  - order/manufacturer head consumes `out4` feature
- The auxiliary branch uses feature tensors, not linear logits.
- Added auxiliary classification loss:
  - `L_hyp = CE(hyp_species_logits, species_target) + CE(hyp_family_logits, family_target) + CE(hyp_order_logits, order_target)`
  - `L_total = L_HCAST_original + lambda_hyp_head * L_hyp`
- Original global KL / Tree-path KL logic remains based on original linear logits.
- Original FPA/TICE and best-FPA checkpoint selection remain based on linear-head predictions.

## Modified Files

- `cast_models/cast_deit_hier.py`
- `deit/main_suppix_hier.py`
- `deit/engine_hier.py`
- `deit/engine_hier_eval.py`

## Added Files

- `cast_models/hyperbolic_layers.py`
- `WORKLOG_HE_HCAST_hyp_aux_valfpa_v1.md`

## Added Arguments

- `--use-hyp-head`: enable the three-level hyperbolic auxiliary classifier.
- `--hyp-dim`: hyperbolic embedding dimension.
- `--hyp-c`: Poincare ball curvature parameter.
- `--hyp-tau`: distance-logit temperature.
- `--hyp-head-dropout`: dropout before the hyperbolic projection.
- `--lambda-hyp-head`: weight for the auxiliary hyperbolic CE loss.
- `--hyp-return-embeddings`: also return hyperbolic embeddings and prototypes for future work.
- `--eval-hyp-head`: print hyperbolic auxiliary metrics during evaluation.

## Poincare Logits

`logits = -d_Poincare(z, prototype) / tau`

where `z = expmap0(Wx)` and prototypes are learned in the tangent space then mapped by `expmap0`.

## Training Command Example

```bash
cd /root/autodl-tmp/HE-HCAST
export PYTHONPATH=deit/:$PYTHONPATH
export PYTHONPATH=deit/dataset/:$PYTHONPATH

nohup python deit/main_suppix_hier.py \
  --model cast_small \
  --batch-size 32 \
  --epochs 100 \
  --num-superpixels 196 \
  --num_workers 8 \
  --globalkl \
  --gk_weight 0.5 \
  --data-set BIRD-HIER-SUPERPIXEL \
  --data-path /root/autodl-tmp/data/CUB_200_2011/images_split_valfpa \
  --eval-split val \
  --output_dir output/bird_he_hcast_hyp_aux_lam0p05_seed0 \
  --finetune /root/autodl-tmp/checkpoints/best_checkpoint.pth \
  --mixup 0.0 \
  --cutmix 0.0 \
  --smoothing 0.1 \
  --save-best-fpa \
  --save-best-tice \
  --use-hyp-head \
  --lambda-hyp-head 0.05 \
  --hyp-dim 128 \
  --hyp-c 1.0 \
  --hyp-tau 0.1 \
  --eval-hyp-head \
  --seed 0 \
  > train_he_hcast_hyp_aux_lam0p05_seed0.log 2>&1 &
```

## Test Detailed Eval Command Example

```bash
cd /root/autodl-tmp/HE-HCAST
export PYTHONPATH=deit/:$PYTHONPATH
export PYTHONPATH=deit/dataset/:$PYTHONPATH

python deit/main_suppix_hier.py \
  --model cast_small \
  --batch-size 32 \
  --num-superpixels 196 \
  --num_workers 8 \
  --data-set BIRD-HIER-SUPERPIXEL \
  --data-path /root/autodl-tmp/data/CUB_200_2011/images_split_valfpa \
  --eval-split test \
  --output_dir output/eval_bird_he_hcast_hyp_aux_lam0p05_seed0_bestfpa_test \
  --resume output/bird_he_hcast_hyp_aux_lam0p05_seed0/best_fpa_checkpoint.pth \
  --mixup 0.0 \
  --cutmix 0.0 \
  --smoothing 0.1 \
  --use-hyp-head \
  --lambda-hyp-head 0.05 \
  --hyp-dim 128 \
  --hyp-c 1.0 \
  --hyp-tau 0.1 \
  --eval-hyp-head \
  --eval \
  --filename results_best_fpa_test.csv
```

## Not Implemented In This Stage

- taxonomy-guided prototype entailment
- order to family to species prototype constraint
- radius loss
- angle-based entailment loss
- instance-level entailment
- sibling contrast
- replace mode
