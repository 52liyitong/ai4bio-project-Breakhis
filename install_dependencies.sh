#!/bin/bash
# DAF-MMD Net 依赖安装脚本

echo "=========================================="
echo "安装 DAF-MMD Net 所需依赖库"
echo "=========================================="
echo ""

# 检查Python版本
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "检测到Python版本: $python_version"
echo ""

# 安装核心依赖
echo "正在安装核心深度学习框架..."
pip install torch>=1.10.0 torchvision>=0.11.0

echo ""
echo "正在安装Vision Transformer库..."
pip install timm>=0.6.0

echo ""
echo "正在安装数据处理库..."
pip install numpy>=1.19.0 pandas>=1.1.0 scikit-learn>=0.24.0

echo ""
echo "正在安装图像处理库..."
pip install Pillow>=8.0.0

echo ""
echo "正在安装可视化库..."
pip install matplotlib>=3.3.0 seaborn>=0.11.0

echo ""
echo "正在安装配置和工具库..."
pip install PyYAML>=5.4.0 tqdm>=4.50.0

echo ""
echo "=========================================="
echo "核心依赖安装完成！"
echo "=========================================="
echo ""

# 可选依赖
read -p "是否安装可选依赖？(wandb用于实验跟踪) [y/N]: " install_optional
if [[ $install_optional == "y" || $install_optional == "Y" ]]; then
    echo ""
    echo "正在安装可选依赖..."
    pip install wandb>=0.12.0
    echo "✓ wandb 安装完成"
fi

echo ""
echo "=========================================="
echo "所有依赖安装完成！"
echo "=========================================="
echo ""
echo "验证安装..."
python3 -c "import torch; import torchvision; import timm; import numpy; import pandas; import sklearn; import PIL; import matplotlib; import yaml; print('✓ 所有核心库导入成功！')"

echo ""
echo "可以使用以下命令开始训练："
echo "  python train_daf_mmd.py --config configs/daf_mmd_net.yaml"

