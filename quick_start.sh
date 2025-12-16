#!/bin/bash
# DAF-MMD Net 快速启动脚本

echo "=========================================="
echo "DAF-MMD Net 训练快速启动"
echo "=========================================="
echo ""

# 检查数据文件
echo "1. 检查数据文件..."
if [ ! -f "train_split_40x.csv" ]; then
    echo "❌ 错误: train_split_40x.csv 不存在"
    exit 1
fi
if [ ! -f "train_split_100x.csv" ]; then
    echo "❌ 错误: train_split_100x.csv 不存在"
    exit 1
fi
if [ ! -f "val_split_40x.csv" ]; then
    echo "❌ 错误: val_split_40x.csv 不存在"
    exit 1
fi
if [ ! -f "val_split_100x.csv" ]; then
    echo "❌ 错误: val_split_100x.csv 不存在"
    exit 1
fi
echo "✓ 数据文件检查通过"
echo ""

# 检查配置文件
echo "2. 检查配置文件..."
if [ ! -f "configs/daf_mmd_net.yaml" ]; then
    echo "❌ 错误: configs/daf_mmd_net.yaml 不存在"
    exit 1
fi
echo "✓ 配置文件检查通过"
echo ""

# 检查CUDA
echo "3. 检查CUDA..."
python3 -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU count: {torch.cuda.device_count()}')" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "⚠️  警告: PyTorch未安装或CUDA检查失败"
fi
echo ""

# 创建输出目录
echo "4. 创建输出目录..."
mkdir -p checkpoints/daf_mmd_net
mkdir -p results/daf_mmd_net
echo "✓ 输出目录创建完成"
echo ""

# 询问是否使用wandb
read -p "5. 是否使用Weights & Biases监控？[y/N]: " use_wandb
if [[ $use_wandb == "y" || $use_wandb == "Y" ]]; then
    WANDB_FLAG="--wandb"
    echo "✓ 将使用wandb监控"
else
    WANDB_FLAG=""
    echo "✓ 不使用wandb监控"
fi
echo ""

# 开始训练
echo "=========================================="
echo "开始训练..."
echo "=========================================="
echo ""

if [ -n "$WANDB_FLAG" ]; then
    python3 train_daf_mmd.py --config configs/daf_mmd_net.yaml $WANDB_FLAG
else
    python3 train_daf_mmd.py --config configs/daf_mmd_net.yaml
fi

echo ""
echo "=========================================="
echo "训练完成！"
echo "=========================================="
echo ""
echo "检查结果："
echo "  - 最佳模型: checkpoints/daf_mmd_net/best_model.pth"
echo "  - 训练历史: results/daf_mmd_net/training_history.png"
echo "  - 模型信息: results/daf_mmd_net/model_info.json"

