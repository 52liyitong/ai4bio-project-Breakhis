"""
数据集加载器
"""
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms


class CancerDataset(Dataset):
    """
    癌症图像数据集加载器
    """
    def __init__(self, csv_file, transform=None, num_classes=8):
        """
        Args:
            csv_file: CSV文件路径 (train_split.csv / val_split.csv / test_split.csv)
            transform: 图像变换
            num_classes: 类别数量
        """
        self.df = pd.read_csv(csv_file)
        self.transform = transform
        self.num_classes = num_classes
        
        # 创建类别到索引的映射
        self.class_names = sorted(self.df['class'].unique())
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.class_names)}
        self.idx_to_class = {idx: cls_name for cls_name, idx in self.class_to_idx.items()}
        
        print(f"数据集包含 {len(self.df)} 张图片")
        print(f"类别数: {len(self.class_names)}")
        print(f"类别列表: {self.class_names}")
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        """
        返回一张图片及其标签
        """
        row = self.df.iloc[idx]
        img_path = row['path']
        label = self.class_to_idx[row['class']]
        
        # 加载图片
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # 返回一个黑色图片作为fallback
            image = Image.new('RGB', (224, 224), color='black')
        
        # 应用变换
        if self.transform:
            image = self.transform(image)
        
        return image, label, img_path
    
    def get_class_weights(self):
        """
        计算类别权重，用于处理类别不平衡
        """
        class_counts = self.df['class'].value_counts()
        weights = 1.0 / torch.tensor([class_counts[cls] for cls in self.class_names], dtype=torch.float)
        weights = weights / weights.sum() * len(self.class_names)
        return weights


def get_transforms(image_size=224, is_training=True):
    """
    获取数据增强变换（原始版本）
    
    Args:
        image_size: 图像尺寸
        is_training: 是否为训练模式
    
    Returns:
        transforms.Compose对象
    """
    if is_training:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=20),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])


def get_transforms_enhanced(image_size=224, is_training=True):
    """
    获取增强版数据增强变换（专门为病理图像和类别不平衡设计）
    
    增强策略说明：
    1. 几何变换：病理图像没有固定方向，可以任意旋转、翻转
    2. 颜色增强：模拟不同的染色条件、扫描设备、光照条件
    3. 高斯模糊：模拟不同焦距和图像质量
    4. 随机擦除：提高模型对局部遮挡的鲁棒性
    
    这些增强可以：
    - 增加训练样本的多样性（特别是少数类）
    - 提高模型的泛化能力
    - 减轻过拟合
    - 部分缓解类别不平衡问题（通过增加少数类的有效样本数）
    
    Args:
        image_size: 图像尺寸
        is_training: 是否为训练模式
    
    Returns:
        transforms.Compose对象
    """
    if is_training:
        return transforms.Compose([
            # 基础resize
            transforms.Resize((image_size, image_size)),
            
            # ===== 几何变换 =====
            # 病理图像可以任意旋转，因为细胞结构没有固定的"上下左右"
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(
                degrees=90,  # 从20度增加到90度，允许更大角度旋转
                interpolation=transforms.InterpolationMode.BILINEAR
            ),
            
            # 随机仿射变换：平移、缩放、剪切
            # 模拟不同的切片位置、放大倍数、切片角度
            transforms.RandomAffine(
                degrees=0,  # 旋转已经在上面做了
                translate=(0.1, 0.1),  # 随机平移10%
                scale=(0.9, 1.1),      # 随机缩放90%-110%
                shear=10,              # 随机剪切±10度
                interpolation=transforms.InterpolationMode.BILINEAR
            ),
            
            # ===== 颜色增强 =====
            # 病理图像的颜色受染色质量、扫描仪、光照等多种因素影响
            # 增强这些变换可以提高模型对不同设备和条件的适应性
            transforms.ColorJitter(
                brightness=0.3,   # 亮度变化 ±30%（从0.2增加）
                contrast=0.3,     # 对比度变化 ±30%（从0.2增加）
                saturation=0.3,   # 饱和度变化 ±30%（从0.2增加）
                hue=0.2          # 色调变化 ±20%（从0.1增加）
            ),
            
            # 随机调整图像锐度
            # 模拟不同的焦距和图像清晰度
            transforms.RandomAdjustSharpness(
                sharpness_factor=2.0,  # 锐化因子
                p=0.3  # 30%概率应用
            ),
            
            # ===== 噪声和模糊 =====
            # 高斯模糊：模拟失焦或低质量图像
            transforms.GaussianBlur(
                kernel_size=3,
                sigma=(0.1, 2.0)  # 模糊程度
            ),
            
            # 转换为Tensor
            transforms.ToTensor(),
            
            # ===== 随机擦除 =====
            # 在Tensor上应用，模拟局部遮挡或缺损
            # 这可以提高模型的鲁棒性，让模型学习从局部特征推断整体
            transforms.RandomErasing(
                p=0.2,  # 20%概率应用
                scale=(0.02, 0.1),  # 擦除区域占图像的2%-10%
                ratio=(0.3, 3.3),   # 擦除区域的宽高比
                value='random'      # 用随机值填充
            ),
            
            # 标准化（使用ImageNet的均值和标准差）
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], 
                std=[0.229, 0.224, 0.225]
            )
        ])
    else:
        # 测试/验证时只做基础变换
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], 
                std=[0.229, 0.224, 0.225]
            )
        ])


if __name__ == "__main__":
    # 测试代码
    train_dataset = CancerDataset(
        csv_file="train_split.csv",
        transform=get_transforms(is_training=True)
    )
    print(f"训练集大小: {len(train_dataset)}")
    
    # 测试加载一张图片
    img, label, path = train_dataset[0]
    print(f"图片形状: {img.shape}, 标签: {label}, 路径: {path}")

