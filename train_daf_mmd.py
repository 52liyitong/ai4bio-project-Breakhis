"""
DAF-MMD Net 训练脚本
支持MMD损失、递增权重策略、渐进式解冻
"""
import argparse
import yaml
import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import time
import json

from data.paired_dataset import PairedMagnificationDataset
from data.dataset import get_transforms, get_transforms_enhanced
from models.daf_mmd_net import DAF_MMD_Net
from utils.focal_loss import FocalLoss
from utils.mmd_loss import MMDLoss
from utils.train_utils import save_checkpoint, load_checkpoint, get_optimizer, get_scheduler
from utils.metrics import plot_training_history

# Weights & Biases - 可选依赖
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("⚠️  wandb not installed. Install with: pip install wandb")


def set_seed(seed):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(config_path):
    """加载配置文件"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def get_mmd_weight(epoch, total_epochs, initial_weight=0.05, final_weight=1.0, start_epoch_ratio=0.5):
    """
    计算当前epoch的MMD权重（递增策略）
    
    Args:
        epoch: 当前epoch（从0开始）
        total_epochs: 总epoch数
        initial_weight: 初始MMD权重
        final_weight: 最终MMD权重
        start_epoch_ratio: 开始增加权重的epoch比例（例如0.5表示50%后开始增加）
    
    Returns:
        当前epoch的MMD权重
    """
    start_epoch = int(total_epochs * start_epoch_ratio)
    
    if epoch < start_epoch:
        # 训练初期，使用初始权重
        return initial_weight
    else:
        # 线性增加到最终权重
        progress = (epoch - start_epoch) / (total_epochs - start_epoch)
        weight = initial_weight + (final_weight - initial_weight) * progress
        return weight


def train_one_epoch(
    model,
    train_loader,
    criterion_class,
    criterion_mmd,
    optimizer,
    device,
    epoch,
    total_epochs,
    lambda_1=1.0,
    lambda_2=1.0,
    lambda_3=1.0,
    mmd_initial_weight=0.05,
    mmd_final_weight=1.0,
    mmd_start_ratio=0.5
):
    """
    训练一个epoch
    
    Returns:
        train_loss, train_acc, mmd_loss_value
    """
    model.train()
    running_loss = 0.0
    running_class_loss = 0.0
    running_mmd_loss = 0.0
    correct_40x = 0
    correct_100x = 0
    correct_final = 0
    total = 0
    
    # 获取当前epoch的MMD权重
    lambda_mmd = get_mmd_weight(
        epoch, total_epochs,
        initial_weight=mmd_initial_weight,
        final_weight=mmd_final_weight,
        start_epoch_ratio=mmd_start_ratio
    )
    
    # 收集特征用于MMD损失计算
    features_40x_list = []
    features_100x_list = []
    
    for batch_idx, (images_40x, images_100x, labels, patient_ids) in enumerate(train_loader):
        images_40x = images_40x.to(device)
        images_100x = images_100x.to(device)
        labels = labels.to(device)
        
        # 前向传播
        outputs = model(images_40x, images_100x)
        
        # 分类损失
        loss_40x = criterion_class(outputs['logits_40x'], labels)
        loss_100x = criterion_class(outputs['logits_100x'], labels)
        loss_final = criterion_class(outputs['logits_final'], labels)
        
        # 收集特征（保留梯度）
        features_40x_list.append(outputs['features_40x'])
        features_100x_list.append(outputs['features_100x'])
        
        # 计算总分类损失
        loss_class = lambda_1 * loss_40x + lambda_2 * loss_100x + lambda_3 * loss_final
        
        # 计算准确率
        _, preds_40x = torch.max(outputs['logits_40x'], 1)
        _, preds_100x = torch.max(outputs['logits_100x'], 1)
        _, preds_final = torch.max(outputs['logits_final'], 1)
        
        correct_40x += (preds_40x == labels).sum().item()
        correct_100x += (preds_100x == labels).sum().item()
        correct_final += (preds_final == labels).sum().item()
        total += labels.size(0)
        
        running_class_loss += loss_class.item()
    
    # 计算MMD损失（在整个训练批次上）
    if len(features_40x_list) > 0 and len(features_100x_list) > 0:
        all_features_40x = torch.cat(features_40x_list, dim=0)
        all_features_100x = torch.cat(features_100x_list, dim=0)
        
        mmd_loss_value = criterion_mmd(all_features_40x, all_features_100x)
        mmd_loss_weighted = lambda_mmd * mmd_loss_value
        running_mmd_loss = mmd_loss_value.item()
    else:
        mmd_loss_value = torch.tensor(0.0, device=device)
        mmd_loss_weighted = torch.tensor(0.0, device=device)
        running_mmd_loss = 0.0
    
    # 总损失
    total_loss = running_class_loss / len(train_loader) + mmd_loss_weighted
    
    # 反向传播
    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()
    
    epoch_class_loss = running_class_loss / len(train_loader)
    epoch_mmd_loss = running_mmd_loss
    epoch_loss = epoch_class_loss + lambda_mmd * epoch_mmd_loss
    epoch_acc_40x = 100.0 * correct_40x / total
    epoch_acc_100x = 100.0 * correct_100x / total
    epoch_acc_final = 100.0 * correct_final / total
    
    return epoch_loss, epoch_acc_final, epoch_mmd_loss, epoch_acc_40x, epoch_acc_100x, lambda_mmd


def validate(
    model,
    val_loader,
    criterion_class,
    criterion_mmd,
    device
):
    """
    验证
    
    Returns:
        val_loss, val_acc, mmd_loss_value
    """
    model.eval()
    running_loss = 0.0
    correct_40x = 0
    correct_100x = 0
    correct_final = 0
    total = 0
    
    features_40x_list = []
    features_100x_list = []
    
    with torch.no_grad():
        for images_40x, images_100x, labels, patient_ids in val_loader:
            images_40x = images_40x.to(device)
            images_100x = images_100x.to(device)
            labels = labels.to(device)
            
            # 前向传播
            outputs = model(images_40x, images_100x)
            
            # 分类损失
            loss_40x = criterion_class(outputs['logits_40x'], labels)
            loss_100x = criterion_class(outputs['logits_100x'], labels)
            loss_final = criterion_class(outputs['logits_final'], labels)
            
            loss = loss_40x + loss_100x + loss_final
            
            # 收集特征
            features_40x_list.append(outputs['features_40x'])
            features_100x_list.append(outputs['features_100x'])
            
            # 计算准确率
            _, preds_40x = torch.max(outputs['logits_40x'], 1)
            _, preds_100x = torch.max(outputs['logits_100x'], 1)
            _, preds_final = torch.max(outputs['logits_final'], 1)
            
            correct_40x += (preds_40x == labels).sum().item()
            correct_100x += (preds_100x == labels).sum().item()
            correct_final += (preds_final == labels).sum().item()
            total += labels.size(0)
            
            running_loss += loss.item()
    
    # 计算MMD损失
    if len(features_40x_list) > 0 and len(features_100x_list) > 0:
        all_features_40x = torch.cat(features_40x_list, dim=0)
        all_features_100x = torch.cat(features_100x_list, dim=0)
        mmd_loss_value = criterion_mmd(all_features_40x, all_features_100x).item()
    else:
        mmd_loss_value = 0.0
    
    epoch_loss = running_loss / len(val_loader)
    epoch_acc_40x = 100.0 * correct_40x / total
    epoch_acc_100x = 100.0 * correct_100x / total
    epoch_acc_final = 100.0 * correct_final / total
    
    return epoch_loss, epoch_acc_final, mmd_loss_value, epoch_acc_40x, epoch_acc_100x


def main(args):
    # 加载配置
    config = load_config(args.config)
    print(f"\n{'='*60}")
    print(f"Experiment: {config['experiment_name']}")
    print(f"Model: DAF-MMD Net")
    print(f"{'='*60}\n")
    
    # 初始化 Weights & Biases
    use_wandb = args.wandb and WANDB_AVAILABLE
    if use_wandb:
        wandb.init(
            project="daf-mmd-net",
            name=config['experiment_name'],
            config=config
        )
        print("✓ Weights & Biases initialized\n")
    
    # 设置随机种子
    set_seed(config['seed'])
    
    # 设置设备
    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # 创建数据集
    print("Loading datasets...")
    transform_type = config['data'].get('transform', 'basic')
    if transform_type == 'enhanced':
        train_transform = get_transforms_enhanced(
            image_size=config['data']['image_size'],
            is_training=True
        )
        val_transform = get_transforms_enhanced(
            image_size=config['data']['image_size'],
            is_training=False
        )
    else:
        train_transform = get_transforms(
            image_size=config['data']['image_size'],
            is_training=True
        )
        val_transform = get_transforms(
            image_size=config['data']['image_size'],
            is_training=False
        )
    
    train_dataset = PairedMagnificationDataset(
        csv_40x=config['data']['train_csv_40x'],
        csv_100x=config['data']['train_csv_100x'],
        transform_40x=train_transform,
        transform_100x=train_transform,
        num_classes=config['model']['num_classes']
    )
    
    val_dataset = PairedMagnificationDataset(
        csv_40x=config['data']['val_csv_40x'],
        csv_100x=config['data']['val_csv_100x'],
        transform_40x=val_transform,
        transform_100x=val_transform,
        num_classes=config['model']['num_classes']
    )
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['data']['batch_size'],
        shuffle=True,
        num_workers=config['data']['num_workers'],
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['data']['batch_size'],
        shuffle=False,
        num_workers=config['data']['num_workers'],
        pin_memory=True
    )
    
    print(f"✓ Train set: {len(train_dataset)} pairs")
    print(f"✓ Val set: {len(val_dataset)} pairs\n")
    
    # 构建模型
    print("Building model...")
    model = DAF_MMD_Net(
        num_classes=config['model']['num_classes'],
        feature_dim=config['model'].get('feature_dim', 2048),
        swin_feature_dim=config['model'].get('swin_feature_dim', 1024),
        attention_reduction=config['model'].get('attention_reduction', 16),
        dropout=config['model'].get('dropout', 0.5),
        use_pretrained=config['model'].get('use_pretrained', True)
    )
    model = model.to(device)
    
    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"✓ Total parameters: {total_params:,}")
    print(f"✓ Trainable parameters: {trainable_params:,}\n")
    
    # 渐进式解冻策略
    if config['training'].get('gradual_unfreezing', False):
        print("Applying gradual unfreezing strategy...")
        # 初始冻结骨干网络
        for param in model.backbone_40x.parameters():
            param.requires_grad = False
        for param in model.backbone_100x.parameters():
            param.requires_grad = False
        print("✓ Backbones frozen initially\n")
    
    # 构建损失函数
    if config['training'].get('use_class_weights', False):
        class_weights = train_dataset.get_class_weights().to(device)
        print(f"Using class weights: {class_weights}")
    else:
        class_weights = None
    
    focal_gamma = config['training'].get('focal_gamma', 2.0)
    criterion_class = FocalLoss(alpha=class_weights, gamma=focal_gamma)
    criterion_mmd = MMDLoss(sigma=config['training'].get('mmd_sigma', 1.0))
    
    print(f"✓ Loss function: Focal Loss (gamma={focal_gamma})")
    print(f"✓ MMD Loss: sigma={config['training'].get('mmd_sigma', 1.0)}\n")
    
    # 构建优化器
    optimizer = get_optimizer(
        model,
        optimizer_name=config['training']['optimizer'],
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay']
    )
    
    # 构建学习率调度器
    scheduler = get_scheduler(
        optimizer,
        scheduler_name=config['training']['scheduler'],
        epochs=config['training']['epochs']
    )
    
    # 加载checkpoint（如果有）
    start_epoch = 0
    best_acc = 0.0
    if args.resume:
        start_epoch, best_acc = load_checkpoint(
            model, args.resume, optimizer, scheduler, device
        )
    
    # 训练历史
    history = {
        'train_loss': [],
        'train_acc': [],
        'train_mmd_loss': [],
        'val_loss': [],
        'val_acc': [],
        'val_mmd_loss': []
    }
    
    # 早停计数器
    patience_counter = 0
    patience = config['training'].get('patience', 15) if config['training'].get('early_stopping', True) else float('inf')
    
    # 损失权重
    lambda_1 = config['training'].get('lambda_1', 1.0)
    lambda_2 = config['training'].get('lambda_2', 1.0)
    lambda_3 = config['training'].get('lambda_3', 1.0)
    mmd_initial_weight = config['training'].get('mmd_initial_weight', 0.05)
    mmd_final_weight = config['training'].get('mmd_final_weight', 1.0)
    mmd_start_ratio = config['training'].get('mmd_start_ratio', 0.5)
    
    # 开始训练
    print(f"\n{'='*60}")
    print("Start Training")
    print(f"{'='*60}\n")
    
    train_start_time = time.time()
    
    for epoch in range(start_epoch, config['training']['epochs']):
        # 渐进式解冻：在指定epoch后解冻骨干网络
        if config['training'].get('gradual_unfreezing', False):
            unfreeze_epoch = config['training'].get('unfreeze_epoch', config['training']['epochs'] // 2)
            if epoch == unfreeze_epoch:
                print(f"\nEpoch {epoch + 1}: Unfreezing backbones...")
                for param in model.backbone_40x.parameters():
                    param.requires_grad = True
                for param in model.backbone_100x.parameters():
                    param.requires_grad = True
                print("✓ Backbones unfrozen\n")
        
        # 训练一个epoch
        train_loss, train_acc, train_mmd_loss, train_acc_40x, train_acc_100x, lambda_mmd = train_one_epoch(
            model, train_loader, criterion_class, criterion_mmd, optimizer, device,
            epoch, config['training']['epochs'],
            lambda_1, lambda_2, lambda_3,
            mmd_initial_weight, mmd_final_weight, mmd_start_ratio
        )
        
        # 验证
        val_loss, val_acc, val_mmd_loss, val_acc_40x, val_acc_100x = validate(
            model, val_loader, criterion_class, criterion_mmd, device
        )
        
        # 更新学习率
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_acc)
            else:
                scheduler.step()
        
        # 记录历史
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['train_mmd_loss'].append(train_mmd_loss)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_mmd_loss'].append(val_mmd_loss)
        
        # 打印当前epoch结果
        current_lr = optimizer.param_groups[0]['lr']
        print(f"\nEpoch {epoch + 1}/{config['training']['epochs']}")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"    - 40X Acc: {train_acc_40x:.2f}% | 100X Acc: {train_acc_100x:.2f}%")
        print(f"  Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        print(f"    - 40X Acc: {val_acc_40x:.2f}% | 100X Acc: {val_acc_100x:.2f}%")
        print(f"  Train MMD Loss: {train_mmd_loss:.4f} | Val MMD Loss: {val_mmd_loss:.4f}")
        print(f"  MMD Weight (λ_MMD): {lambda_mmd:.4f}")
        print(f"  Learning Rate: {current_lr:.6f}")
        
        # 记录到 wandb
        if use_wandb:
            wandb.log({
                'epoch': epoch + 1,
                'train/loss': train_loss,
                'train/accuracy': train_acc,
                'train/accuracy_40x': train_acc_40x,
                'train/accuracy_100x': train_acc_100x,
                'train/mmd_loss': train_mmd_loss,
                'val/loss': val_loss,
                'val/accuracy': val_acc,
                'val/accuracy_40x': val_acc_40x,
                'val/accuracy_100x': val_acc_100x,
                'val/mmd_loss': val_mmd_loss,
                'learning_rate': current_lr,
                'mmd_weight': lambda_mmd,
                'best_val_accuracy': best_acc
            })
        
        # 保存最佳模型
        if val_acc > best_acc:
            best_acc = val_acc
            patience_counter = 0
            
            if config['checkpoint']['save_best_only']:
                best_path = os.path.join(
                    config['checkpoint']['save_dir'],
                    'best_model.pth'
                )
                save_checkpoint(model, optimizer, scheduler, epoch, best_acc, best_path)
                print(f"  ✓ New best model! Acc: {best_acc:.2f}%")
        else:
            patience_counter += 1
        
        # 定期保存checkpoint
        if (epoch + 1) % config['checkpoint'].get('save_freq', 10) == 0:
            checkpoint_path = os.path.join(
                config['checkpoint']['save_dir'],
                f'checkpoint_epoch_{epoch + 1}.pth'
            )
            save_checkpoint(model, optimizer, scheduler, epoch, best_acc, checkpoint_path)
        
        # 早停
        if patience_counter >= patience:
            print(f"\n✓ Early stopping triggered after {patience} epochs without improvement.")
            break
        
        print(f"  Best Val Acc so far: {best_acc:.2f}%")
        print("-" * 60)
    
    # 计算总训练时间
    train_end_time = time.time()
    total_training_time = train_end_time - train_start_time
    hours = int(total_training_time // 3600)
    minutes = int((total_training_time % 3600) // 60)
    seconds = int(total_training_time % 60)
    
    print(f"\n{'='*60}")
    print("Training Completed!")
    print(f"Best Validation Accuracy: {best_acc:.2f}%")
    print(f"Total Training Time: {hours}h {minutes}m {seconds}s")
    print(f"{'='*60}\n")
    
    # 保存训练历史图
    if config['results'].get('plot_training_history', True):
        history_path = os.path.join(
            config['results']['save_dir'],
            'training_history.png'
        )
        plot_training_history(history, save_path=history_path)
    
    # 完成 wandb 记录
    if use_wandb:
        wandb.finish()
        print("✓ Weights & Biases logging completed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DAF-MMD Net")
    parser.add_argument('--config', type=str, required=True, help='Path to configuration YAML file')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume training from')
    parser.add_argument('--wandb', action='store_true', help='Enable Weights & Biases logging')
    
    args = parser.parse_args()
    main(args)

