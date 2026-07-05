# HCAST-main 复现项目完整说明

## 1. 项目基本信息

项目名称为 HCAST-main，项目路径为 `/root/autodl-tmp/HCAST-main`。该项目是论文 **Visually Consistent Hierarchical Image Classification** 的官方代码复现项目，README 中标注该论文发表于 ICLR 2025，代码实现名称为 H-CAST。项目任务类型是层次图像分类，当前重点复现数据集为 CUB-200-2011，层级为 species / family / order。

需要明确说明：当前 `/root/autodl-tmp/HCAST-main` 是 HCAST 原始 baseline 复现版本，没有加入后续的双曲空间 prototype、Poincare ball、feature-level hyperbolic alignment、species-to-parent aggregation、entailment loss 等个人改进内容。

## 2. 项目在我研究中的定位

HCAST-main 在当前研究中应定位为 reproduced HCAST baseline。后续研究方向是非欧空间 / 双曲空间下的层次图像分类与层次表征学习，主数据集是 CUB-200-2011，层级结构为 species / family / order。HCAST-main 的作用是提供原始 HCAST 方法在同一数据、同一层次标签设置下的对照结果，便于后续方法报告相对于 baseline 的变化。

因此，组会、论文实验记录或后续对比表中应将本项目结果称为“复现的 HCAST baseline”，而不是个人提出的新方法结果。

## 3. 论文与方法背景

README 显示本项目复现论文 **Visually Consistent Hierarchical Image Classification**。该论文关注的问题是：在层次图像分类中，模型不仅要在最细粒度类别上分类正确，还要保证上层类别预测与下层类别预测在层次路径上相互一致。例如，对 CUB 鸟类图像而言，模型预测的 species、family、order 应当构成一条合法的生物分类路径。

HCAST 的核心思想是利用视觉上更一致的区域或 token 表示来进行层次分类。README 中强调该方法希望不同层级的分类结果都建立在一致的视觉线索上，而不是每个层级各自依赖互相冲突的图像证据。代码层面上，HCAST 使用 superpixel / segment 生成视觉区域，再经过 CAST / ViT 风格的层次化 transformer block 和 graph pooling，最后在不同层次输出 species、family、order 的分类结果。

## 4. 项目目录结构

```text
/root/autodl-tmp/HCAST-main
├── README.md                         # 项目说明、论文信息、安装、训练和评估命令
├── requirements.txt                  # Python 依赖
├── arrange_birds.py                  # 将 CUB 原始 images 划分为 images_split/train 和 images_split/test
├── cast_models/                      # CAST / HCAST 模型结构与 graph pooling 模块
│   ├── cast_deit_hier.py             # HCAST 层次分类模型核心实现
│   ├── cast_deit.py                  # 非层次 CAST-DeiT 相关模型
│   ├── cast.py                       # CAST 基础实现
│   ├── graph_pool.py                 # graph pooling
│   ├── modules.py                    # pooling、conv stem 等模块
│   └── utils.py                      # segment mean 等工具函数
├── deit/                             # 训练、评估、loss、数据集构建与 DeiT 相关代码
│   ├── main_suppix_hier.py           # HCAST superpixel 层次训练/评估入口
│   ├── main_hier.py                  # Hier-ViT 层次训练/评估入口
│   ├── engine_hier.py                # HCAST 训练和普通评估循环
│   ├── engine_hier_eval.py           # 详细评估与 FPA/TICE 计算
│   ├── losses.py                     # DistillationLoss 包装
│   ├── mixup_hier.py                 # 层次标签 mixup/cutmix
│   └── dataset/                      # CUB、Aircraft、BREEDS、iNat 等数据集读取
├── data/                             # BREEDS/iNat 等层次树和 label 文件
├── images/                           # README 中使用的示意图
└── output/                           # 当前服务器上已有训练输出、日志、checkpoint、results.csv
```

## 5. 关键代码文件说明

| 文件路径 | 作用 | 为什么重要 |
| ---- | -- | ----- |
| `README.md` | 说明论文、安装环境、CUB/Aircraft/BREEDS/iNat 训练与评估命令 | 判断项目来源和官方推荐命令的主要依据 |
| `arrange_birds.py` | 将 CUB-200-2011 原始 `images` 划分为 `images_split/train` 和 `images_split/test` | 决定 CUB 数据在本项目中的目录组织 |
| `deit/main_suppix_hier.py` | HCAST superpixel 版本训练和评估入口，注册 argparse 参数，构建 dataset、model、optimizer、scheduler，保存 checkpoint 和 log | 当前 CUB HCAST baseline 的核心入口 |
| `deit/main_hier.py` | Hier-ViT 层次分类入口 | 可作为非 superpixel ViT 层次 baseline 的入口，但当前 HCAST 输出主要来自 `main_suppix_hier.py` |
| `deit/engine_hier.py` | 训练一个 epoch，计算 species/family/manu 三层 loss；普通 evaluate 中计算 Acc@1、Acc@5、family@1、manu@1 和各层 loss | 决定训练损失和主要日志指标 |
| `deit/engine_hier_eval.py` | 详细评估，写出 `results.csv`，计算 FPA 和 TICE | 层次一致性指标的主要依据 |
| `deit/dataset/datasets.py` | 根据 `--data-set` 构建不同数据集，CUB 的 `BIRD-HIER-SUPERPIXEL` 返回 `[200, 38, 13]` | 确认 species/family/order 标签数量 |
| `deit/dataset/birds_seeds.py` | CUB superpixel 数据集，读取图像、生成 SEEDS superpixel、返回 `sample, segments, target, family_target, order_target` | HCAST 输入 segment 的来源 |
| `deit/dataset/birds.py` | 非 superpixel CUB 层次数据集 | Hier-ViT 或不使用 superpixel 时的数据读取实现 |
| `deit/dataset/birds_get_tree_target_2.py` | CUB 层次映射，包含 `trees`、`trees_order_to_family`、`trees_family_to_species` | species 到 family / order 映射的核心文件 |
| `deit/mixup_hier.py` | 对 species、family、manu/order 三层标签分别做 mixup/cutmix soft target | 解释 `--mixup`、`--cutmix` 和层次 soft label 的依据 |
| `deit/losses.py` | `DistillationLoss` 包装标准 criterion | 当前 `distillation-type=none` 时主要透传基础 loss |
| `cast_models/cast_deit_hier.py` | HCAST 模型定义，注册 `cast_small` 等模型；使用 segment mean、graph pooling 和多层分类 head | HCAST 核心模块位置 |
| `cast_models/graph_pool.py` | graph pooling 实现 | CAST/HCAST token 聚合的重要组成 |
| `cast_models/modules.py` | Pooling、ConvStem 等模型模块 | 支撑 CAST backbone 构造 |
| `output/*/log.txt` | 每个 epoch 的 JSON 格式训练和验证指标 | 已复现结果的主要来源 |
| `output/*/results.csv` | 详细评估输出，列为 `m_gt,m_pred,f_gt,f_pred,s_gt,s_pred` | 反算 FPA/TICE 的依据 |

当前项目中未找到独立的 shell 训练脚本；训练命令主要来自 `README.md`，实际输出参数需要结合 `main_suppix_hier.py`、日志和输出目录名整理。

## 6. 数据集与层次标签

CUB-200-2011 在当前服务器上的实际路径为 `/root/autodl-tmp/data/CUB_200_2011`。HCAST 训练使用的图像路径是 `/root/autodl-tmp/data/CUB_200_2011/images_split`，其中 `train` 和 `test` 各有 200 个类别目录。轻量检查结果显示，`images_split/train` 有 5994 张图像，`images_split/test` 有 5794 张图像。

在 `deit/dataset/datasets.py` 中，当 `--data-set BIRD-HIER-SUPERPIXEL` 时，代码将 root 设置为：

```python
root = os.path.join(args.data_path, 'train' if is_train else 'test')
```

并调用 `birds_seeds.ImageFolder`，同时设置 `nb_classes = [200, 38, 13]`。因此，本项目的 CUB 三层标签数量为：

| 层级 | 代码变量 | 类别数 | 说明 |
| ---- | ---- | ----: | ---- |
| species | `target` / `outputs` | 200 | 最细粒度 CUB bird species |
| family | `family_targets` / `family_out` | 38 | 中间层 family |
| order | `mf_targets` / `manu_out` / `manufacturer_head` | 13 | 最高层 order；代码沿用了 Aircraft 中的 `manu` 命名 |

CUB 层次映射位于 `deit/dataset/birds_get_tree_target_2.py`。其中 `trees` 的每一项形如 `[species_id, order_id, family_id]`，在 `birds_seeds.py` 中通过 `trees[target][1]-1` 得到 order，通过 `trees[target][2]-1` 得到 family。由于 PyTorch 类别索引从 0 开始，代码会对映射中的 1-based id 减 1。

## 7. 模型结构与核心流程

从代码角度看，HCAST-main 的核心流程是：输入图像先在 `birds_seeds.ImageFolder` 中经过 transform，并用 OpenCV SEEDS 生成 superpixel segment；`cast_models/cast_deit_hier.py` 中的 `CAST.forward_features(x, y)` 将图像送入 patch embedding，然后根据 segment map 调用 `segment_mean_nd` 将 patch 特征聚合到 superpixel 区域上；随后模型经过四组 transformer blocks 和 graph pooling。对于 CUB 三层分类，模型在不同 stage 的输出上接不同分类 head：`out2` 接 species head，`out3` 接 family head，`out4` 接 manufacturer/order head。训练时 `engine_hier.py` 分别计算 species、family、order 三个 cross entropy 或 soft target loss，并可额外加入 `globalkl`；评估时统计 species Acc@1/Acc@5、family@1、manu/order@1，并在详细评估中计算整条路径一致性 FPA 和 TICE。

```mermaid
flowchart LR
    A[Input Image] --> B[Transform + SEEDS Superpixel]
    B --> C[Patch / ConvStem Embedding]
    C --> D[Segment Mean over Superpixels]
    D --> E[CAST Blocks + Graph Pooling]
    E --> F[out2 Species Head]
    E --> G[out3 Family Head]
    E --> H[out4 Order/manu Head]
    F --> I[Species Loss + Acc@1/Acc@5]
    G --> J[Family Loss + Family@1]
    H --> K[Order Loss + manu@1]
    I --> L[FPA/TICE in detailed evaluation]
    J --> L
    K --> L
```

## 8. 训练命令与参数解释

README 中给出的 CUB H-CAST 官方示例命令为：

```bash
export PYTHONPATH=deit/:$PYTHONPATH
export PYTHONPATH=deit/dataset/:$PYTHONPATH

python deit/main_suppix_hier.py \
  --model cast_small \
  --batch-size 256 \
  --epochs 100 \
  --num-superpixels 196 --num_workers 8 \
  --globalkl --gk_weight 0.5 \
  --data-set BIRD-HIER-SUPERPIXEL \
  --data-path /data/CUB_200_2011/images_split \
  --output_dir ./output/bird_hcast \
  --finetune best_checkpoint.pth
```

结合当前 AutoDL 路径和输出目录，baseline no-mix seed=0 可整理为如下命令。该命令为“根据 README、`main_suppix_hier.py` 参数、输出目录名和日志整理”，当前项目文件中未找到完整 shell 命令记录：

```bash
export PYTHONPATH=deit/:$PYTHONPATH
export PYTHONPATH=deit/dataset/:$PYTHONPATH

python deit/main_suppix_hier.py \
  --model cast_small \
  --batch-size 32 \
  --epochs 100 \
  --num-superpixels 196 \
  --num_workers 8 \
  --globalkl \
  --gk_weight 0.5 \
  --data-set BIRD-HIER-SUPERPIXEL \
  --data-path /root/autodl-tmp/data/CUB_200_2011/images_split \
  --output_dir output/bird_hcast_baseline_nomix_from_original_pretrain_v1 \
  --finetune <ImageNet-pretrained CAST checkpoint> \
  --mixup 0.0 \
  --cutmix 0.0 \
  --seed 0
```

| 参数 | 示例值 | 含义 |
| ---- | ---- | ---- |
| `--model` | `cast_small` | 通过 timm `create_model` 创建的模型名，HCAST 对应 `cast_models/cast_deit_hier.py` 中注册的 `cast_small` |
| `--data-set` | `BIRD-HIER-SUPERPIXEL` | 数据集类型，表示 CUB 三层标签并使用 superpixel segment |
| `--data-path` | `/root/autodl-tmp/data/CUB_200_2011/images_split` | 数据根目录，代码会自动拼接 `train` 或 `test` |
| `--output_dir` | `output/bird_hcast_baseline_nomix_from_original_pretrain_v1` | checkpoint、`log.txt`、`results.csv` 保存目录 |
| `--batch-size` | `32` 或 README 示例 `256` | 每个 iteration 的 batch size；当前输出目录名显示复现实验使用过 bs32 |
| `--epochs` | `100` | 训练 epoch 数；完整日志目录有 100 行 epoch 记录 |
| `--finetune` | checkpoint path | 从 ImageNet 预训练 CAST checkpoint 初始化权重 |
| `--mixup` | `0.0` | mixup alpha；大于 0 时启用 mixup |
| `--cutmix` | `0.0` | cutmix alpha；大于 0 时启用 cutmix |
| `--smoothing` | `0.1` | label smoothing，未启用 mixup 时传入 `LabelSmoothingCrossEntropy` |
| `--globalkl` | enabled | 在三层 logits 拼接后加入全局 KL loss |
| `--gk_weight` | `0.5` | global KL loss 权重，README CUB 示例为 0.5 |
| `--num-superpixels` | `196` | SEEDS superpixel 目标数量 |
| `--input-size` | `224` | 输入图像尺寸 |
| `--lr` | 默认 `5e-4` | 基础学习率；代码中会按 batch size 和 world size 线性缩放，除非设置 `--unscale-lr` |
| `--warmup-lr` | 默认 `1e-6` | warmup 初始学习率 |
| `--weight-decay` | 默认 `0.05` | optimizer weight decay |
| `--drop-path` | 默认 `0.1` | stochastic depth rate |
| `--resume` | checkpoint path | 从训练 checkpoint 恢复或用于评估 |
| `--eval` | enabled | 只执行评估，不训练 |
| `--filename` | `results.csv` | `evaluate_detail` 输出 CSV 文件名 |

## 9. 评估命令与 checkpoint 说明

README 给出的评估命令模板是：

```bash
python deit/main_suppix_hier.py \
  --model cast_small \
  --batch-size 256 \
  --num-superpixels 196 --num_workers 8 \
  --data-set INAT21-MINI-HIER-SUPERPIXEL \
  --data-path iNat2021 \
  --output_dir ./output/inat21_mini_hcast \
  --resume ./output/inat21_mini_hcast/best_checkpoint.pth \
  --eval
```

针对当前 CUB baseline，可整理为：

```bash
python deit/main_suppix_hier.py \
  --model cast_small \
  --batch-size 32 \
  --num-superpixels 196 \
  --num_workers 8 \
  --data-set BIRD-HIER-SUPERPIXEL \
  --data-path /root/autodl-tmp/data/CUB_200_2011/images_split \
  --output_dir output/bird_hcast_baseline_nomix_from_original_pretrain_v1 \
  --resume output/bird_hcast_baseline_nomix_from_original_pretrain_v1/best_checkpoint.pth \
  --eval
```

`main_suppix_hier.py` 的保存逻辑显示，每个 epoch 会保存 `checkpoint.pth`，当 `test_acc1` 刷新最高值时保存 `best_checkpoint.pth`。因此当前项目中的 `best_checkpoint.pth` 是按 species `Acc@1` 最优保存的 checkpoint。

当前项目中未找到 `best_fpa_checkpoint.pth` 或 `best_tice_checkpoint.pth`，也未找到按 FPA/TICE 单独保存 checkpoint 的代码逻辑。`best_fpa_checkpoint` 若在后续实验中出现，通常可理解为按 FPA 最优保存；`best_tice_checkpoint` 通常可理解为按 TICE 最低保存。但在当前 HCAST-main 文件中没有这些 checkpoint，不能将其写作已存在结果。

| Checkpoint | 路径 | 大小 | 修改时间 | 说明 |
| ---- | ---- | ----: | ---- | ---- |
| `best_checkpoint.pth` | `output/bird_hcast_baseline_nomix_from_original_pretrain_v1/best_checkpoint.pth` | 435001759 bytes | 2026-05-27 20:44 | 按 species Acc@1 最优保存 |
| `checkpoint.pth` | `output/bird_hcast_baseline_nomix_from_original_pretrain_v1/checkpoint.pth` | 434996444 bytes | 2026-05-27 20:47 | 最后一次常规 checkpoint |
| `best_fpa_checkpoint.pth` | 当前项目文件中未找到 | - | - | 未找到对应文件和保存逻辑 |
| `best_tice_checkpoint.pth` | 当前项目文件中未找到 | - | - | 未找到对应文件和保存逻辑 |

## 10. 已复现结果汇总

结果来自 `output/*/log.txt` 和 `output/*/results.csv`。`log.txt` 保存普通评估指标；`results.csv` 保存每张测试图像的三层预测，可据此按 `engine_hier_eval.py` 的逻辑反算 FPA/TICE。CUB test 集为 5794 张图像。

| 实验目录 | Checkpoint | Acc@1 | Acc@5 | Family@1 | Order@1 / manu@1 | FPA | TICE | 备注 |
| ---- | ---------- | ----: | ----: | -------: | ---------------: | --: | ---: | -- |
| `output/bird_hcast_baseline_nomix_from_original_pretrain_v1` | `best_checkpoint.pth` 对应日志 best epoch 94 | 84.812 | 96.807 | 95.064 | 98.861 | 当前文件中未检索到该 checkpoint 对应单独 FPA | 当前文件中未检索到该 checkpoint 对应单独 TICE | `log.txt` 中 species Acc@1 最优 |
| `output/bird_hcast_baseline_nomix_from_original_pretrain_v1` | final / `results.csv` | 84.415 | 96.893 | 94.995 | 98.706 | 82.793% | 4.332% | `results.csv` 反算 FPA/TICE；与 prompt 给定 FPA/TICE 一致 |
| `output/bird_hcast_baseline_nomix_from_original_pretrain_v1` | prompt 已知 baseline no-mix seed=0 | 84.432 | 96.876 | 94.978 | 98.740 | 82.793% | 4.332% | 该行数值来自本 prompt 提供的已知结果；普通日志中未检索到完全相同的一行 |
| `output/bird_hcast_full_bs32` | `best_checkpoint.pth` 对应日志 best epoch 95 | 83.500 | 96.911 | 94.563 | 98.533 | 当前文件中未检索到该 checkpoint 对应单独 FPA | 当前文件中未检索到该 checkpoint 对应单独 TICE | `log.txt` 中 species Acc@1 最优 |
| `output/bird_hcast_full_bs32` | final / `results.csv` | 83.414 | 97.100 | 94.701 | 98.637 | 81.464% | 5.195% | 完整 100 epoch 日志 |
| `output/bird_hcast_bs32_test` | epoch 0 | 0.483 | 2.848 | 2.088 | 64.808 | 0.155% | 92.113% | 仅 1 行日志，疑似测试运行 |
| `output/bird_hcast_smoke` | epoch 0 | 0.518 | 2.779 | 5.592 | 67.587 | 0.138% | 86.365% | 仅 1 行日志，疑似 smoke run |

baseline no-mix seed=0 的 prompt 已知结果还包括：`sploss 0.745`、`fmloss 0.278`、`mfloss 0.106`。这些数值与 `output/bird_hcast_baseline_nomix_from_original_pretrain_v1/log.txt` 最后一行的 `test_sploss 0.7450025`、`test_famloss 0.2784611`、`test_manuloss 0.1062139` 一致。

## 11. 指标解释

`Acc@1` 是最细粒度 species 分类的 top-1 accuracy，对应 `engine_hier.py` 中 `accuracy(output, target, topk=(1, 5))` 的 top-1。它衡量模型是否正确识别具体鸟类物种。

`Acc@5` 是 species 分类的 top-5 accuracy，衡量真实 species 是否出现在模型前 5 个预测中。对于 200 类 CUB 细粒度分类，它可以反映模型在相近物种间的候选识别能力。

`Family@1` 是 family 层级 top-1 accuracy，对应 `family_out` 和 `family_targets`。它衡量模型是否正确识别中间层 family。

`Order@1` / `manu@1` 是 order 层级 top-1 accuracy。在代码中变量名为 `manu_acc1`、`manu_out`、`mf_targets`、`manufacturer_head`，这是从 Aircraft 数据集的 manufacturer 命名沿用而来；在 CUB 中实际对应 order 层级。

`FPA` 是 full path accuracy。`engine_hier_eval.py` 中只有当 species、family、order 三层预测都分别等于其 ground truth 时，`fpa_cnt` 才增加。因此 FPA 衡量整条层次预测路径是否完全正确。

`TICE` 是 tree inconsistency error。`engine_hier_eval.py` 中会检查预测出的层次路径是否存在于合法树结构中。对 BIRD 数据集，代码构造 `[pred_species+1, pred_order+1, pred_family+1]` 并判断是否在 `birds_trees` 中；最终打印 `(total_cnt - tice_cnt) / total_cnt * 100`。因此 TICE 越低，说明预测路径越少违反层次结构。

`sploss` 是 species 层级 cross entropy 或 soft target loss，对应 `output` 与 `target`。

`fmloss` / `famloss` 是 family 层级 loss，对应 `family_out` 与 `family_targets`。

`mfloss` / `manuloss` 是 order 层级 loss，在代码中沿用 `manufacturer` 或 `manu` 命名，对应 `manu_out` 与 `mf_targets`。

## 12. 与论文原始结果的关系

README 中列出了若干数据集的官方 FPA 和 checkpoint 下载链接，包括 iNat21-Mini、Entity-30、Entity-13、Non-Living-26、Living-17；当前 README 表格中未列出 CUB-200-2011 的官方原文数值。因此，当前项目文件中未找到可直接用于对照 CUB 论文原始结果的 README 表格。

当前复现结果中，baseline no-mix seed=0 的 species Acc@1 约为 84.4，FPA 为 82.793%，TICE 为 4.332%。这些结果可以作为后续改进方法的 baseline 对照。由于当前项目文件中未找到 CUB 原文结果表，不能仅凭当前文件断言该复现已经超过原文或达到 SOTA。

需要特别说明：HCAST-main 是 baseline 复现项目，当前结果主要用于后续改进方法的对照，而不是个人创新结果。

## 13. 当前项目还没有改进的说明

当前 `/root/autodl-tmp/HCAST-main` 仍然是原始 HCAST baseline 复现代码。项目中未发现双曲空间 prototype、Poincare ball、feature-level hyperbolic alignment、species-to-parent aggregation、entailment loss 等后续改进模块。当前模型仍使用欧式线性分类 head 和标准 cross entropy / label smoothing / optional global KL 的训练方式。

因此，在论文或汇报中不应将本目录下的结果描述为 HE-HCAST、HCAST-headrel 或双曲空间改进方法结果。

## 14. 后续如果要在此基础上改进，应该关注哪些文件

如果后续要加入双曲空间层次学习，可以优先关注以下位置，但这些仅是未来可能修改点，不表示当前已经实现：

| 关注点 | 可能涉及文件 | 说明 |
| ---- | ---- | ---- |
| 模型输出特征位置 | `cast_models/cast_deit_hier.py` | `forward_features` 返回 `out2/out3/out4`，当前分别进入 species/family/order head |
| 分类 head 定义 | `cast_models/cast_deit_hier.py` | `self.head`、`self.family_head`、`self.manufacturer_head` 是加入 prototype 或双曲 head 的主要位置 |
| loss 计算位置 | `deit/engine_hier.py` | 三层 loss 和 `globalkl` 在这里组合，可加入层次一致性或双曲约束 |
| 详细评估指标 | `deit/engine_hier_eval.py` | FPA/TICE 的计算位于这里，后续可增加新的层次一致性指标 |
| CUB 层次映射 | `deit/dataset/birds_get_tree_target_2.py` | species-family-order 树结构位于这里，可作为构造父子关系、原型聚合或 entailment 约束的依据 |
| 数据集返回格式 | `deit/dataset/birds_seeds.py` | 当前返回 image、segments、species、family、order，可扩展额外层次元信息 |
| argparse 参数注册 | `deit/main_suppix_hier.py` | 新增 loss 权重、双曲曲率、prototype 数量等参数应在这里注册 |
| mixup/cutmix 层次标签 | `deit/mixup_hier.py` | 若新增层次 soft target 或父子聚合，需要检查 mixup 对多层标签的处理 |

## 15. 项目复现结论

HCAST-main 已经在 CUB-200-2011 上完成了 HCAST baseline 的基础复现，产生了 species、family、order/manu、FPA、TICE 等层次分类指标。当前最重要的 baseline 结果是 no-mix seed=0：Acc@1 约 84.4，Family@1 约 95.0，Order/manu@1 约 98.7，FPA 82.793%，TICE 4.332%。

该 baseline 的价值在于：它提供了原始 HCAST 方法在同一服务器、同一 CUB 数据划分、同一三层标签体系下的可复查对照结果。后续双曲空间层次学习方法应以该结果为对照，谨慎报告相对提升，并明确区分 reproduced HCAST baseline 与个人提出的方法。

## 16. 附录：实际检查过的文件与命令

实际检查过的主要文件包括：

| 文件 | 检查目的 |
| ---- | ---- |
| `README.md` | 论文、安装、训练、评估命令和官方结果表 |
| `deit/main_suppix_hier.py` | 参数、训练入口、checkpoint 和日志保存逻辑 |
| `deit/engine_hier.py` | 训练 loss 与普通评估指标 |
| `deit/engine_hier_eval.py` | FPA/TICE 和 `results.csv` 输出逻辑 |
| `deit/dataset/datasets.py` | CUB 数据集构建与 `[200, 38, 13]` 标签数量 |
| `deit/dataset/birds_seeds.py` | CUB superpixel 数据读取与三层标签返回 |
| `deit/dataset/birds.py` | CUB 非 superpixel 层次数据读取 |
| `deit/dataset/birds_get_tree_target_2.py` | species-family-order 层次映射 |
| `deit/mixup_hier.py` | 层次 mixup/cutmix 标签处理 |
| `deit/losses.py` | loss 包装 |
| `cast_models/cast_deit_hier.py` | HCAST 模型结构、分层 head 和 forward 流程 |
| `output/*/log.txt` | 已有训练日志 |
| `output/*/results.csv` | 详细评估预测结果 |

实际运行过的轻量命令包括：

```bash
pwd
find . -maxdepth 3 -type f
find . -maxdepth 2 -type d
sed -n '1,240p' README.md
sed -n '1,260p' deit/main_suppix_hier.py
sed -n '261,620p' deit/main_suppix_hier.py
sed -n '1,280p' deit/engine_hier.py
sed -n '1,320p' deit/engine_hier_eval.py
sed -n '1,280p' deit/dataset/datasets.py
sed -n '1,220p' deit/dataset/birds_seeds.py
sed -n '1,260p' deit/dataset/birds_get_tree_target_2.py
sed -n '1,280p' cast_models/cast_deit_hier.py
find output -maxdepth 2 -type f -printf '%p\t%s bytes\t%TY-%Tm-%Td %TH:%TM\n'
tail -n 20 output/bird_hcast_baseline_nomix_from_original_pretrain_v1/log.txt
tail -n 20 output/bird_hcast_full_bs32/log.txt
tail -n 20 output/bird_hcast_bs32_test/log.txt
tail -n 20 output/bird_hcast_smoke/log.txt
grep -R "FPA\|TICE\|Acc@1\|84.432\|82.793" -n . --exclude='*.pth' --exclude-dir='__pycache__'
wc -l output/*/results.csv
head -n 5 output/bird_hcast_baseline_nomix_from_original_pretrain_v1/results.csv
find /root/autodl-tmp/data/CUB_200_2011/images_split/train -mindepth 1 -maxdepth 1 -type d | wc -l
find /root/autodl-tmp/data/CUB_200_2011/images_split/test -mindepth 1 -maxdepth 1 -type d | wc -l
find /root/autodl-tmp/data/CUB_200_2011/images_split/train -type f | wc -l
find /root/autodl-tmp/data/CUB_200_2011/images_split/test -type f | wc -l
```

此外，还运行了一个轻量 Python 解析脚本，用于读取 JSON 日志和 `results.csv`，并按 `engine_hier_eval.py` 的逻辑反算 FPA/TICE。曾尝试读取 checkpoint 中的 `args` 元数据，但由于 `torch.load` 存在 pickle 反序列化风险，自动安全审查拒绝执行；本文档因此未使用 checkpoint 反序列化结果作为依据。
