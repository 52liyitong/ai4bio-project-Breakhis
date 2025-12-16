"""
训练脚本
支持7个实验组的训练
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

from data.dataset import CancerDataset, get_transforms, get_transforms_enhanced
from models import SimpleCNN, get_ctranspath_model, get_ctranspath_legacy, LEGACY_AVAILABLE
from utils.train_utils import (
    train_one_epoch, validate, save_checkpoint, 
    load_checkpoint, get_optimizer, get_scheduler
)
from utils.metrics import plot_training_history
from utils.focal_loss import FocalLoss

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


def build_model(config):
    """根据配置构建模型"""
    model_name = config['model']['name']
    num_classes = config['model']['num_classes']
    
    if model_name == 'simple_cnn':
        model = SimpleCNN(
            num_classes=num_classes,
            dropout=config['model'].get('dropout', 0.5)
        )
    elif model_name == 'ctranspath':
        # 对于Groups 2-4（使用ctranspath.pth），优先使用legacy实现
        use_legacy = (config['model'].get('pretrained_path') not in [None, 'imagenet'] 
                     and LEGACY_AVAILABLE)
        
        if use_legacy:
            print("使用TransPath原始实现（避免timm版本冲突）")
            model = get_ctranspath_legacy(
                num_classes=num_classes,
                pretrained_path=config['model'].get('pretrained_path', 'ctranspath.pth'),
                classifier_type=config['model'].get('classifier_type', 'linear'),
                freeze_backbone=config['model'].get('freeze_backbone', True)
            )
        else:
            model = get_ctranspath_model(
                num_classes=num_classes,
                group=config['group'],
                ctranspath_weight_path=config['model'].get('pretrained_path', 'ctranspath.pth')
            )
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    return model


def main(args):
    # 加载配置
    config = load_config(args.config)
    print(f"\n{'='*60}")
    print(f"Experiment: {config['experiment_name']}")
    print(f"Group: {config['group']}")
    print(f"{'='*60}\n")
    
    # 初始化 Weights & Biases
    use_wandb = args.wandb and WANDB_AVAILABLE
    if use_wandb:
        wandb.init(
            project="cancer-classification",  # 项目名称
            name=config['experiment_name'],    # 实验名称
            group=config['group'],             # 实验组
            config=config,                     # 保存配置
            tags=[config['model']['name'], config['group']]
        )
        print("✓ Weights & Biases initialized\n")
    elif args.wandb and not WANDB_AVAILABLE:
        print("⚠️  wandb requested but not available. Install with: pip install wandb\n")
    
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
        print("✓ Using enhanced transforms for training/validation\n")
    else:
        train_transform = get_transforms(
            image_size=config['data']['image_size'],
            is_training=True
        )
        val_transform = get_transforms(
            image_size=config['data']['image_size'],
            is_training=False
        )
    
    train_dataset = CancerDataset(
        csv_file=config['data']['train_csv'],
        transform=train_transform,
        num_classes=config['model']['num_classes']
    )
    
    val_dataset = CancerDataset(
        csv_file=config['data']['val_csv'],
        transform=val_transform,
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
    
    print(f"✓ Train set: {len(train_dataset)} images")
    print(f"✓ Val set: {len(val_dataset)} images\n")
    
    # 构建模型
    print("Building model...")
    model = build_model(config)
    model = model.to(device)
    
    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"✓ Total parameters: {total_params:,}")
    print(f"✓ Trainable parameters: {trainable_params:,}\n")
    
    # 保存模型信息
    model_info = {
        'experiment_name': config['experiment_name'],
        'group': config['group'],
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'model_name': config['model']['name']
    }
    
    # 构建损失函数
    loss_type = config['training'].get('loss', 'cross_entropy')
    
    if config['training'].get('use_class_weights', False):
        class_weights = train_dataset.get_class_weights().to(device)
        print(f"\nUsing class weights: {class_weights}")
    else:
        class_weights = None
    
    if loss_type == 'focal_loss':
        # 使用Focal Loss
        focal_gamma = config['training'].get('focal_gamma', 2.0)
        criterion = FocalLoss(alpha=class_weights, gamma=focal_gamma)
        print(f"✓ Loss function: Focal Loss (gamma={focal_gamma})")
    else:
        # 使用标准的CrossEntropyLoss
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        print(f"✓ Loss function: CrossEntropyLoss")
    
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
        'val_loss': [],
        'val_acc': []
    }
    
    # 早停计数器
    patience_counter = 0
    patience = config['training'].get('patience', 15) if config['training'].get('early_stopping', True) else float('inf')
    
    # 开始训练
    print(f"\n{'='*60}")
    print("Start Training")
    print(f"{'='*60}\n")
    
    # 记录训练开始时间
    train_start_time = time.time()
    
    for epoch in range(start_epoch, config['training']['epochs']):
        # 训练一个epoch
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch + 1
        )
        
        # 验证
        val_loss, val_acc, _, _, _ = validate(
            model, val_loader, criterion, device, phase='Val'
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
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # 打印当前epoch结果
        current_lr = optimizer.param_groups[0]['lr']
        print(f"\nEpoch {epoch + 1}/{config['training']['epochs']}")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        print(f"  Learning Rate: {current_lr:.6f}")
        
        # 记录到 wandb
        if use_wandb:
            wandb.log({
                'epoch': epoch + 1,
                'train/loss': train_loss,
                'train/accuracy': train_acc,
                'val/loss': val_loss,
                'val/accuracy': val_acc,
                'learning_rate': current_lr,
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
    
    # 保存训练信息
    model_info['training_time_seconds'] = total_training_time
    model_info['training_time_formatted'] = f"{hours}h {minutes}m {seconds}s"
    model_info['best_val_accuracy'] = best_acc
    model_info['total_epochs'] = epoch + 1 - start_epoch
    
    info_path = os.path.join(config['results']['save_dir'], 'model_info.json')
    os.makedirs(os.path.dirname(info_path), exist_ok=True)
    with open(info_path, 'w') as f:
        json.dump(model_info, f, indent=4)
    print(f"✓ Model info saved to {info_path}")
    
    # 保存训练历史图
    if config['results'].get('plot_training_history', True):
        history_path = os.path.join(
            config['results']['save_dir'],
            'training_history.png'
        )
        plot_training_history(history, save_path=history_path)
    
    # 完成 wandb 记录
    if use_wandb:
        # 记录最终指标
        wandb.log({
            'final/best_val_accuracy': best_acc,
            'final/training_time_seconds': total_training_time,
            'final/total_epochs': epoch + 1 - start_epoch,
            'final/total_parameters': model_info['total_parameters'],
            'final/trainable_parameters': model_info['trainable_parameters']
        })
        # 记录训练历史图
        if config['results'].get('plot_training_history', True):
            wandb.log({"training_history": wandb.Image(history_path)})
        wandb.finish()
        print("✓ Weights & Biases logging completed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train cancer classification model")
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help='Path to configuration YAML file'
    )
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Path to checkpoint to resume training from'
    )
    parser.add_argument(
        '--wandb',
        action='store_true',
        help='Enable Weights & Biases logging'
    )
    
    args = parser.parse_args()
    main(args)

