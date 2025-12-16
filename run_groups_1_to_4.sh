#!/bin/bash
# 运行Group 1-4的训练和测试脚本
# 支持通过 --wandb=true 启用Weights & Biases日志记录
#
# 使用方法:
#   bash run_groups_1_to_4.sh                # 不使用wandb
#   bash run_groups_1_to_4.sh --wandb=true   # 启用wandb

set -e  # 遇到错误立即退出

# 解析命令行参数
USE_WANDB=false

for arg in "$@"; do
    case $arg in
        --wandb=true)
            USE_WANDB=true
            shift
            ;;
        --wandb=false)
            USE_WANDB=false
            shift
            ;;
        *)
            # 未知参数
            ;;
    esac
done

# 显示配置
echo "============================================================"
echo "🚀 运行 Groups 1-4 训练实验"
echo "============================================================"
echo ""
echo "实验组:"
echo "  Group 1: Simple CNN (Baseline)"
echo "  Group 2: CTransPath + Linear + Frozen"
echo "  Group 3: CTransPath + MLP + Frozen"
echo "  Group 4: CTransPath + Linear + Finetune ⭐"
echo ""
echo "数据集: BreaKHis_v1 (高分辨率)"
echo "损失函数: CrossEntropyLoss"
echo "Wandb日志: $USE_WANDB"
echo ""
echo "预计训练时间: 约40-60分钟"
echo ""
echo "============================================================"
echo ""

# 确保在正确的目录
cd /songjian/zixuan

# 记录开始时间
start_time=$(date +%s)

# 准备wandb参数
if [ "$USE_WANDB" = true ]; then
    WANDB_FLAG="--use_wandb"
    echo "✓ Wandb已启用，训练日志将上传到 wandb.ai"
    echo ""
else
    WANDB_FLAG=""
    echo "✓ Wandb未启用，只使用本地日志"
    echo ""
fi

# ============================================================
# Group 1: Simple CNN (Baseline)
# ============================================================
echo ""
echo "============================================================"
echo "实验 1/4: Group 1 - Simple CNN (Baseline)"
echo "============================================================"
echo "开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo ""

python train.py --config configs/group1_cnn.yaml $WANDB_FLAG
python test.py --config configs/group1_cnn.yaml

echo ""
echo "✓ Group 1 完成"
echo ""

# ============================================================
# Group 2: CTransPath + Linear + Frozen
# ============================================================
echo ""
echo "============================================================"
echo "实验 2/4: Group 2 - CTransPath + Linear + Frozen"
echo "============================================================"
echo "开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo ""

python train.py --config configs/group2_ctrans_linear_frozen.yaml $WANDB_FLAG
python test.py --config configs/group2_ctrans_linear_frozen.yaml

echo ""
echo "✓ Group 2 完成"
echo ""

# ============================================================
# Group 3: CTransPath + MLP + Frozen
# ============================================================
echo ""
echo "============================================================"
echo "实验 3/4: Group 3 - CTransPath + MLP + Frozen"
echo "============================================================"
echo "开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo ""

python train.py --config configs/group3_ctrans_mlp_frozen.yaml $WANDB_FLAG
python test.py --config configs/group3_ctrans_mlp_frozen.yaml

echo ""
echo "✓ Group 3 完成"
echo ""

# ============================================================
# Group 4: CTransPath + Linear + Finetune (最重要)
# ============================================================
echo ""
echo "============================================================"
echo "实验 4/4: Group 4 - CTransPath + Linear + Finetune ⭐"
echo "============================================================"
echo "开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo ""

python train.py --config configs/group4_ctrans_linear_finetune.yaml $WANDB_FLAG
python test.py --config configs/group4_ctrans_linear_finetune.yaml

echo ""
echo "✓ Group 4 完成"
echo ""

# ============================================================
# 完成并显示总结
# ============================================================
end_time=$(date +%s)
duration=$((end_time - start_time))
hours=$((duration / 3600))
minutes=$(((duration % 3600) / 60))

echo ""
echo "============================================================"
echo "✓ 所有实验完成！"
echo "============================================================"
echo ""
echo "完成时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "总用时: ${hours}小时 ${minutes}分钟"
echo ""
echo "结果保存在:"
echo "  - results/group1_cnn/"
echo "  - results/group2_ctrans_linear_frozen/"
echo "  - results/group3_ctrans_mlp_frozen/"
echo "  - results/group4_ctrans_linear_finetune/"
echo ""

if [ "$USE_WANDB" = true ]; then
    echo "Wandb日志已上传，查看链接在各个实验的终端输出中"
    echo ""
fi

echo "查看详细对比:"
echo "  python compare_experiments.py"
echo ""
echo "============================================================"

