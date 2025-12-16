# DAF-MMD Net 使用说明

## 概述

DAF-MMD Net (Dual-Stream Feature Extraction with MMD Domain Alignment) 是一个用于处理非对齐多倍率病理图像的深度学习模型。该模型采用决策层融合（Late Fusion）策略，结合MMD损失实现领域不变性。

## 架构特点

1. **异构双流特征提取器**：
   - 40X流：ResNet-152V2 + CBAM-SE Attention + GAP
   - 100X流：Swin Transformer + CBAM-SE Attention + GAP

2. **领域泛化模块**：使用MMD损失对齐40X和100X特征分布

3. **决策层融合**：通过元分类器融合两个流的独立决策

## 文件结构

```
├── models/
│   ├── daf_mmd_net.py          # DAF-MMD Net模型定义
│   └── cbam_se.py              # CBAM-SE注意力模块
├── data/
│   └── paired_dataset.py       # 配对数据集加载器（40X/100X）
├── utils/
│   ├── mmd_loss.py             # MMD损失函数
│   └── patient_kfold.py       # 患者级K-Fold交叉验证
├── train_daf_mmd.py            # 训练脚本
└── configs/
    └── daf_mmd_net.yaml        # 配置文件
```

## 使用步骤

### 1. 准备数据

确保你有以下CSV文件：
- `train_split_40x.csv` - 40X训练集
- `train_split_100x.csv` - 100X训练集
- `val_split_40x.csv` - 40X验证集
- `val_split_100x.csv` - 100X验证集

CSV文件应包含以下列：
- `path`: 图像路径
- `patient_id`: 患者ID
- `class`: 类别名称
- `binary_label`: 二分类标签（'Benign' 或 'Malignant'）

### 2. 患者级K-Fold交叉验证（可选）

如果需要K-Fold交叉验证：

```bash
python utils/patient_kfold.py \
    --csv_40x train_split_40x.csv \
    --csv_100x train_split_100x.csv \
    --n_splits 5 \
    --output_dir ./kfold_splits \
    --random_state 42
```

这将生成5个fold的训练/验证CSV文件。

### 3. 配置训练参数

编辑 `configs/daf_mmd_net.yaml` 文件，设置：
- 数据路径
- 模型参数
- 训练超参数
- MMD损失权重策略

关键配置项：
- `mmd_initial_weight`: 初始MMD权重（默认0.05）
- `mmd_final_weight`: 最终MMD权重（默认1.0）
- `mmd_start_ratio`: 开始增加MMD权重的epoch比例（默认0.5，即50%后开始增加）
- `gradual_unfreezing`: 是否使用渐进式解冻（默认true）

### 4. 训练模型

```bash
python train_daf_mmd.py \
    --config configs/daf_mmd_net.yaml \
    [--resume checkpoint_path] \
    [--wandb]
```

参数说明：
- `--config`: 配置文件路径（必需）
- `--resume`: 恢复训练的checkpoint路径（可选）
- `--wandb`: 启用Weights & Biases日志记录（可选）

### 5. 监控训练

训练过程中会输出：
- 每个epoch的训练/验证损失和准确率
- 40X流和100X流的独立准确率
- MMD损失值
- 当前MMD权重（λ_MMD）

训练历史图会保存在 `results/daf_mmd_net/training_history.png`。

## 损失函数

总损失函数：

```
L_Total = λ₁·L_Class(P_40X, Y) + λ₂·L_Class(P_100X, Y) + λ₃·L_Class(P_Final, Y) + λ_MMD·L_MMD(V_40X, V_100X)
```

其中：
- `L_Class`: Focal Loss（gamma=2.0）
- `L_MMD`: MMD损失
- `λ_MMD`: 递增权重策略（训练初期0.05，逐渐增加到1.0）

## MMD权重调度策略

MMD权重采用递增策略：
- **训练初期**（前50% epoch）：`λ_MMD = 0.05`
- **训练后期**（后50% epoch）：`λ_MMD` 线性从0.05增加到1.0

这种策略确保：
1. 模型先学习基本的病理学特征
2. 然后逐渐强制对齐40X和100X的特征分布

## 渐进式解冻策略

如果启用 `gradual_unfreezing`：
1. **初始阶段**：冻结ResNet-152V2和Swin Transformer骨干网络，只训练分类头和MMD模块
2. **解冻阶段**（默认在50% epoch时）：解冻所有参数，使用较低学习率微调整个网络

## 模型输出

模型输出包含：
- `logits_40x`: 40X流的分类logits
- `logits_100x`: 100X流的分类logits
- `logits_final`: 融合后的分类logits
- `features_40x`: 40X特征向量（用于MMD损失）
- `features_100x`: 100X特征向量（用于MMD损失）

## 注意事项

1. **内存占用**：由于是双流架构，内存占用较大，建议使用较小的batch size（如8）
2. **数据配对**：确保40X和100X数据能够正确配对（基于patient_id和class）
3. **预训练权重**：模型默认使用ImageNet预训练权重，确保网络连接正常
4. **患者级划分**：必须基于患者ID进行数据集划分，确保同一患者的所有图像在同一fold中

## 依赖项

确保安装以下依赖：
- PyTorch >= 1.10.0
- torchvision >= 0.11.0
- timm >= 0.6.0（用于Swin Transformer和ResNet）
- pandas, numpy, scikit-learn
- PyYAML

## 引用

如果使用本代码，请引用相关论文。

