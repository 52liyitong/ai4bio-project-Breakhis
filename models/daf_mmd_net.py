"""
DAF-MMD Net: Dual-Stream Feature Extraction with MMD Domain Alignment
异构双流特征提取器 + MMD领域对齐 + 决策层融合
"""
import torch
import torch.nn as nn
import torchvision.models as models
import timm


class DAF_MMD_Net(nn.Module):
    """
    DAF-MMD Net模型
    
    架构：
    1. 40X流：ResNet-152V2 + CBAM-SE Attention + GAP -> V_40X
    2. 100X流：Swin Transformer + CBAM-SE Attention + GAP -> V_100X
    3. 独立分类头：FC Head_40X, FC Head_100X
    4. 元分类器：Late Fusion (P_40X, P_100X) -> P_Final
    """
    def __init__(
        self,
        num_classes=2,  # 二分类：Benign vs Malignant
        feature_dim=2048,  # ResNet-152V2的输出特征维度
        swin_feature_dim=1024,  # Swin Transformer的输出特征维度
        attention_reduction=16,
        dropout=0.5,
        use_pretrained=True
    ):
        """
        Args:
            num_classes: 分类类别数（默认2：良性/恶性）
            feature_dim: 40X流特征维度（ResNet-152V2输出）
            swin_feature_dim: 100X流特征维度（Swin Transformer输出）
            attention_reduction: CBAM-SE注意力模块的压缩比例
            dropout: Dropout比率
            use_pretrained: 是否使用ImageNet预训练权重
        """
        super(DAF_MMD_Net, self).__init__()
        
        # 导入CBAM-SE模块
        from models.cbam_se import CBAM_SE
        
        # ========== 40X流：ResNet-152V2 ==========
        # 使用ResNet-152V2（torchvision中没有V2，使用ResNet-152）
        # 注意：torchvision的ResNet-152实际上是V1，但我们可以使用它
        # 或者使用timm中的resnet152
        resnet = timm.create_model(
            'resnet152',
            pretrained=use_pretrained,
            features_only=False,
            num_classes=0  # 移除分类头
        )
        
        # 获取ResNet的特征提取部分
        # timm的resnet152返回的是特征图，我们需要获取最后一层的特征
        self.backbone_40x = nn.Sequential(*list(resnet.children())[:-2])
        
        # ResNet-152的最后一层输出通道数
        resnet_out_channels = 2048
        
        # CBAM-SE注意力模块
        self.attention_40x = CBAM_SE(
            in_channels=resnet_out_channels,
            reduction=attention_reduction
        )
        
        # 全局平均池化
        self.gap_40x = nn.AdaptiveAvgPool2d(1)
        
        # 特征维度投影（统一到feature_dim用于MMD对齐）
        self.feature_proj_40x = nn.Linear(resnet_out_channels, feature_dim)
        
        # ========== 100X流：Swin Transformer ==========
        # 使用Swin Transformer作为100X流的骨干网络
        # timm中的swin_base_patch4_window7_224
        # 不使用features_only，直接使用标准输出（会返回特征向量）
        swin = timm.create_model(
            'swin_base_patch4_window7_224',
            pretrained=use_pretrained,
            num_classes=0  # 移除分类头，返回特征
        )
        
        # Swin Transformer的特征提取
        self.backbone_100x = swin
        
        # Swin Transformer的输出特征维度
        # swin_base的输出维度通常是1024
        swin_out_channels = self.backbone_100x.num_features  # 动态获取特征维度
        
        # 由于Swin Transformer输出的是特征向量而不是特征图，
        # 我们需要使用不同的处理方式
        # 不使用CBAM-SE（因为需要特征图），直接使用特征向量
        self.attention_100x = None  # Swin输出是向量，不需要空间注意力
        self.gap_100x = None  # 不需要GAP，已经是向量
        
        # 特征维度投影（统一到feature_dim，与40X流对齐，用于MMD损失）
        # 注意：这里投影到feature_dim而不是swin_feature_dim，确保MMD计算时维度一致
        self.feature_proj_100x = nn.Linear(swin_out_channels, feature_dim)
        
        # 额外的投影层用于分类（如果需要不同的维度）
        self.feature_proj_100x_classifier = nn.Linear(feature_dim, swin_feature_dim)
        
        # ========== 分类头 ==========
        # 40X流的独立分类头
        self.classifier_40x = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes)
        )
        
        # 100X流的独立分类头
        self.classifier_100x = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(swin_feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes)
        )
        
        # ========== 元分类器（Late Fusion） ==========
        # 将两个流的概率拼接后输入MLP
        meta_input_dim = num_classes * 2  # P_40X + P_100X
        self.meta_classifier = nn.Sequential(
            nn.Linear(meta_input_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(64, num_classes)
        )
    
    def forward(self, x_40x, x_100x):
        """
        前向传播
        
        Args:
            x_40x: 40X图像 (B, 3, H, W)
            x_100x: 100X图像 (B, 3, H, W)
        
        Returns:
            dict包含：
                - logits_40x: 40X流的logits
                - logits_100x: 100X流的logits
                - logits_final: 融合后的logits
                - features_40x: 40X特征向量（用于MMD损失）
                - features_100x: 100X特征向量（用于MMD损失）
        """
        # ========== 40X流 ==========
        # 特征提取
        feat_map_40x = self.backbone_40x(x_40x)  # (B, 2048, H', W')
        
        # CBAM-SE注意力增强
        feat_map_40x = self.attention_40x(feat_map_40x)
        
        # 全局平均池化
        feat_vec_40x = self.gap_40x(feat_map_40x)  # (B, 2048, 1, 1)
        feat_vec_40x = feat_vec_40x.view(feat_vec_40x.size(0), -1)  # (B, 2048)
        
        # 特征投影（统一到feature_dim，用于MMD对齐）
        v_40x = self.feature_proj_40x(feat_vec_40x)  # (B, feature_dim)
        
        # 分类（使用v_40x）
        logits_40x = self.classifier_40x(v_40x)  # (B, num_classes)
        
        # ========== 100X流 ==========
        # 特征提取（Swin输出特征向量）
        feat_vec_100x = self.backbone_100x(x_100x)  # (B, C) - Swin直接输出特征向量
        
        # 特征投影（统一到feature_dim，与40X流对齐，用于MMD损失）
        v_100x = self.feature_proj_100x(feat_vec_100x)  # (B, feature_dim)
        
        # 分类（使用投影后的特征）
        v_100x_for_classifier = self.feature_proj_100x_classifier(v_100x)  # (B, swin_feature_dim)
        logits_100x = self.classifier_100x(v_100x_for_classifier)  # (B, num_classes)
        
        # ========== 决策层融合（Late Fusion） ==========
        # 获取概率
        prob_40x = torch.softmax(logits_40x, dim=1)  # (B, num_classes)
        prob_100x = torch.softmax(logits_100x, dim=1)  # (B, num_classes)
        
        # 拼接概率向量
        prob_concat = torch.cat([prob_40x, prob_100x], dim=1)  # (B, num_classes*2)
        
        # 元分类器
        logits_final = self.meta_classifier(prob_concat)  # (B, num_classes)
        
        return {
            'logits_40x': logits_40x,
            'logits_100x': logits_100x,
            'logits_final': logits_final,
            'features_40x': v_40x,  # 用于MMD损失
            'features_100x': v_100x  # 用于MMD损失
        }


if __name__ == "__main__":
    # 测试代码
    print("="*60)
    print("测试 DAF-MMD Net")
    print("="*60)
    
    # 创建模型
    model = DAF_MMD_Net(
        num_classes=2,
        feature_dim=2048,
        swin_feature_dim=1024,
        use_pretrained=False  # 测试时不加载预训练权重
    )
    
    # 创建测试数据
    batch_size = 4
    x_40x = torch.randn(batch_size, 3, 224, 224)
    x_100x = torch.randn(batch_size, 3, 224, 224)
    
    print(f"\n输入形状:")
    print(f"  40X: {x_40x.shape}")
    print(f"  100X: {x_100x.shape}")
    
    # 前向传播
    outputs = model(x_40x, x_100x)
    
    print(f"\n输出形状:")
    print(f"  logits_40x: {outputs['logits_40x'].shape}")
    print(f"  logits_100x: {outputs['logits_100x'].shape}")
    print(f"  logits_final: {outputs['logits_final'].shape}")
    print(f"  features_40x: {outputs['features_40x'].shape}")
    print(f"  features_100x: {outputs['features_100x'].shape}")
    
    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n参数量:")
    print(f"  总参数量: {total_params:,}")
    print(f"  可训练参数量: {trainable_params:,}")
    
    print("\n✓ DAF-MMD Net 测试通过！")

