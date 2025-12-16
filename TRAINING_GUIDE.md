# DAF-MMD Net 训练完整指南

## 📋 训练前准备清单

### 1. 检查数据文件

确保以下CSV文件存在：
```bash
# 检查文件是否存在
ls -lh train_split_40x.csv train_split_100x.csv val_split_40x.csv val_split_100x.csv
```

CSV文件应包含以下列：
- `path`: 图像完整路径
- `patient_id`: 患者ID（用于配对）
- `class`: 类别名称
- `binary_label`: 二分类标签（'Benign' 或 'Malignant'）

### 2. 检查数据配对

确保40X和100X数据能够正确配对（基于patient_id和class）：
```python
# 快速检查配对情况
import pandas as pd

df_40x = pd.read_csv("train_split_40x.csv")
df_100x = pd.read_csv("train_split_100x.csv")

# 检查患者ID和类别是否匹配
common_patients = set(df_40x['patient_id'].unique()) & set(df_100x['patient_id'].unique())
print(f"共同患者数: {len(common_patients)}")
print(f"40X患者数: {len(df_40x['patient_id'].unique())}")
print(f"100X患者数: {len(df_100x['patient_id'].unique())}")
```

### 3. 检查GPU/CPU

```bash
# 检查CUDA是否可用
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU count: {torch.cuda.device_count()}')"
```

如果没有GPU，需要在配置文件中将 `device: "cuda"` 改为 `device: "cpu"`（训练会很慢）

## 🚀 开始训练

### 方法1：基础训练（推荐）

```bash
python train_daf_mmd.py --config configs/daf_mmd_net.yaml
```

### 方法2：使用Weights & Biases监控（可选）

```bash
# 首先安装wandb
pip install wandb

# 登录wandb（首次使用）
wandb login

# 使用wandb训练
python train_daf_mmd.py --config configs/daf_mmd_net.yaml --wandb
```

### 方法3：从checkpoint恢复训练

```bash
python train_daf_mmd.py \
    --config configs/daf_mmd_net.yaml \
    --resume checkpoints/daf_mmd_net/checkpoint_epoch_20.pth
```

## ⚙️ 配置文件说明

### 关键参数调整

**`configs/daf_mmd_net.yaml`** 中的关键参数：

#### 1. 数据配置
```yaml
data:
  batch_size: 8  # 根据GPU内存调整
  # GPU内存充足可以增加到16或32
  # GPU内存不足可以减少到4
```

#### 2. 训练配置
```yaml
training:
  learning_rate: 1e-4  # 初始学习率
  epochs: 100  # 总训练轮数
  
  # MMD权重策略
  mmd_initial_weight: 0.05  # 初始MMD权重（训练初期较小）
  mmd_final_weight: 1.0  # 最终MMD权重
  mmd_start_ratio: 0.5  # 50% epoch后开始增加MMD权重
  
  # 渐进式解冻
  gradual_unfreezing: true  # 是否启用
  unfreeze_epoch: 50  # 解冻骨干网络的epoch
```

#### 3. 早停配置
```yaml
training:
  early_stopping: true
  patience: 15  # 验证集准确率15个epoch不提升则停止
```

## 📊 训练过程监控

### 1. 实时输出

训练过程中会显示：
```
Epoch 1/100
  Train Loss: 0.6234 | Train Acc: 65.23%
    - 40X Acc: 64.12% | 100X Acc: 66.34%
  Val Loss: 0.5891 | Val Acc: 68.45%
    - 40X Acc: 67.23% | 100X Acc: 69.67%
  Train MMD Loss: 0.1234 | Val MMD Loss: 0.1123
  MMD Weight (λ_MMD): 0.0500
  Learning Rate: 0.000100
  ✓ New best model! Acc: 68.45%
  Best Val Acc so far: 68.45%
```

### 2. 保存的文件

训练过程中会保存：
- **模型checkpoint**: `checkpoints/daf_mmd_net/best_model.pth`
- **训练历史图**: `results/daf_mmd_net/training_history.png`
- **模型信息**: `results/daf_mmd_net/model_info.json`

### 3. 训练历史图

训练完成后会自动生成训练历史图，包含：
- 训练/验证损失曲线
- 训练/验证准确率曲线
- MMD损失曲线

## 🔍 常见问题排查

### 问题1：内存不足（OOM）

**症状**：
```
RuntimeError: CUDA out of memory
```

**解决方案**：
1. 减小batch_size（在配置文件中）
2. 减小图像尺寸（image_size: 224 → 192）
3. 使用梯度累积（需要修改训练脚本）

### 问题2：数据配对失败

**症状**：
```
ValueError: 未找到任何配对的40X和100X样本！
```

**解决方案**：
1. 检查CSV文件中的patient_id和class是否匹配
2. 确保40X和100X数据来自同一数据集
3. 检查CSV文件路径是否正确

### 问题3：MMD损失为NaN

**症状**：
```
Train MMD Loss: nan
```

**解决方案**：
1. 减小MMD权重（mmd_initial_weight: 0.05 → 0.01）
2. 调整MMD sigma参数（mmd_sigma: 1.0 → 0.5）
3. 检查特征是否包含NaN值

### 问题4：训练速度慢

**解决方案**：
1. 增加num_workers（数据加载线程数）
2. 使用GPU训练（确保device: "cuda"）
3. 减小图像尺寸
4. 使用混合精度训练（需要修改训练脚本）

## 📈 训练建议

### 1. 渐进式训练策略

**阶段1（前50% epoch）**：
- 冻结骨干网络
- 只训练分类头和MMD模块
- MMD权重较小（0.05）

**阶段2（后50% epoch）**：
- 解冻骨干网络
- 微调整个网络
- MMD权重逐渐增加（0.05 → 1.0）

### 2. 学习率调整

- **初始学习率**: 1e-4（适合AdamW）
- **如果使用SGD**: 建议1e-3
- **如果训练不稳定**: 减小到5e-5

### 3. 批次大小选择

- **GPU内存8GB**: batch_size = 4
- **GPU内存16GB**: batch_size = 8-16
- **GPU内存24GB+**: batch_size = 16-32

## 🎯 训练后验证

训练完成后，检查：

1. **最佳模型**: `checkpoints/daf_mmd_net/best_model.pth`
2. **训练历史**: `results/daf_mmd_net/training_history.png`
3. **模型信息**: `results/daf_mmd_net/model_info.json`

## 📝 训练日志示例

```
============================================================
Experiment: daf_mmd_net
Model: DAF-MMD Net
============================================================

Using device: cuda

Loading datasets...
✓ Train set: 1418 pairs
✓ Val set: 272 pairs

Building model...
✓ Total parameters: 123,456,789
✓ Trainable parameters: 45,678,901

✓ Loss function: Focal Loss (gamma=2.0)
✓ MMD Loss: sigma=1.0

============================================================
Start Training
============================================================

Epoch 1/100
  Train Loss: 0.6234 | Train Acc: 65.23%
    - 40X Acc: 64.12% | 100X Acc: 66.34%
  Val Loss: 0.5891 | Val Acc: 68.45%
    - 40X Acc: 67.23% | 100X Acc: 69.67%
  Train MMD Loss: 0.1234 | Val MMD Loss: 0.1123
  MMD Weight (λ_MMD): 0.0500
  Learning Rate: 0.000100
  ✓ New best model! Acc: 68.45%
  Best Val Acc so far: 68.45%
------------------------------------------------------------
```

## 🔗 相关文件

- **训练脚本**: `train_daf_mmd.py`
- **配置文件**: `configs/daf_mmd_net.yaml`
- **模型定义**: `models/daf_mmd_net.py`
- **数据集**: `data/paired_dataset.py`
- **MMD损失**: `utils/mmd_loss.py`

## 💡 提示

1. **首次训练**: 建议先用小数据集测试，确保代码正常运行
2. **监控训练**: 使用wandb可以实时查看训练曲线
3. **保存checkpoint**: 定期保存checkpoint，防止训练中断
4. **调整超参数**: 根据验证集表现调整学习率和MMD权重

祝训练顺利！🎉

