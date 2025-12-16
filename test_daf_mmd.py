"""
快速测试DAF-MMD Net模型
验证模型架构是否正确
"""
import torch
from models.daf_mmd_net import DAF_MMD_Net
from utils.mmd_loss import MMDLoss
from utils.focal_loss import FocalLoss

print("="*60)
print("测试 DAF-MMD Net 模型")
print("="*60)

# 创建模型
print("\n1. 创建模型...")
model = DAF_MMD_Net(
    num_classes=2,
    feature_dim=2048,
    swin_feature_dim=1024,
    use_pretrained=False  # 测试时不加载预训练权重
)
print("✓ 模型创建成功")

# 创建测试数据
print("\n2. 创建测试数据...")
batch_size = 4
x_40x = torch.randn(batch_size, 3, 224, 224)
x_100x = torch.randn(batch_size, 3, 224, 224)
labels = torch.randint(0, 2, (batch_size,))
print(f"✓ 40X输入形状: {x_40x.shape}")
print(f"✓ 100X输入形状: {x_100x.shape}")
print(f"✓ 标签形状: {labels.shape}")

# 前向传播
print("\n3. 前向传播...")
outputs = model(x_40x, x_100x)
print(f"✓ logits_40x形状: {outputs['logits_40x'].shape}")
print(f"✓ logits_100x形状: {outputs['logits_100x'].shape}")
print(f"✓ logits_final形状: {outputs['logits_final'].shape}")
print(f"✓ features_40x形状: {outputs['features_40x'].shape}")
print(f"✓ features_100x形状: {outputs['features_100x'].shape}")

# 测试损失函数
print("\n4. 测试损失函数...")
criterion_class = FocalLoss(gamma=2.0)
criterion_mmd = MMDLoss(sigma=1.0)

loss_40x = criterion_class(outputs['logits_40x'], labels)
loss_100x = criterion_class(outputs['logits_100x'], labels)
loss_final = criterion_class(outputs['logits_final'], labels)
mmd_loss = criterion_mmd(outputs['features_40x'], outputs['features_100x'])

print(f"✓ 分类损失 (40X): {loss_40x.item():.4f}")
print(f"✓ 分类损失 (100X): {loss_100x.item():.4f}")
print(f"✓ 分类损失 (Final): {loss_final.item():.4f}")
print(f"✓ MMD损失: {mmd_loss.item():.4f}")

# 测试反向传播
print("\n5. 测试反向传播...")
total_loss = loss_40x + loss_100x + loss_final + 0.1 * mmd_loss
total_loss.backward()
print("✓ 反向传播成功")

# 统计参数量
print("\n6. 统计参数量...")
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"✓ 总参数量: {total_params:,}")
print(f"✓ 可训练参数量: {trainable_params:,}")

print("\n" + "="*60)
print("✓ 所有测试通过！模型可以正常使用。")
print("="*60)

