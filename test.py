"""
测试脚本
在测试集上评估训练好的模型
"""
import argparse
import yaml
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import json

from data.dataset import CancerDataset, get_transforms
from models import SimpleCNN, get_ctranspath_model, get_ctranspath_legacy, LEGACY_AVAILABLE
from utils.train_utils import validate
from utils.metrics import (
    calculate_metrics, plot_confusion_matrix, save_predictions
)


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
    print(f"Testing: {config['experiment_name']}")
    print(f"Group: {config['group']}")
    print(f"{'='*60}\n")
    
    # 设置设备
    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # 创建测试数据集
    print("Loading test dataset...")
    test_transform = get_transforms(
        image_size=config['data']['image_size'],
        is_training=False
    )
    
    test_dataset = CancerDataset(
        csv_file=config['data']['test_csv'],
        transform=test_transform,
        num_classes=config['model']['num_classes']
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['data']['batch_size'],
        shuffle=False,
        num_workers=config['data']['num_workers'],
        pin_memory=True
    )
    
    print(f"✓ Test set: {len(test_dataset)} images\n")
    
    # 构建模型
    print("Building model...")
    model = build_model(config)
    model = model.to(device)
    
    # 加载训练好的权重
    if not args.checkpoint:
        # 默认加载best_model.pth
        checkpoint_path = os.path.join(
            config['checkpoint']['save_dir'],
            'best_model.pth'
        )
    else:
        checkpoint_path = args.checkpoint
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    print(f"Loading checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✓ Model loaded from epoch {checkpoint['epoch']}\n")
    
    # 损失函数
    criterion = nn.CrossEntropyLoss()
    
    # 开始测试
    print(f"{'='*60}")
    print("Start Testing")
    print(f"{'='*60}\n")
    
    test_loss, test_acc, all_preds, all_labels, all_probs = validate(
        model, test_loader, criterion, device, phase='Test'
    )
    
    print(f"\n{'='*60}")
    print(f"Test Results")
    print(f"{'='*60}")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.2f}%")
    
    # 计算详细指标
    class_names = test_dataset.class_names
    
    # 获取二分类标签（Benign vs Malignant）
    # 定义哪些类别是良性，哪些是恶性
    benign_classes = ['adenosis', 'fibroadenoma', 'phyllodes_tumor', 'tubular_adenoma']
    malignant_classes = ['ductal_carcinoma', 'lobular_carcinoma', 'mucinous_carcinoma', 'papillary_carcinoma']
    
    # 将8分类标签映射到二分类
    binary_labels_true = []
    binary_labels_pred = []
    
    for label in all_labels:
        class_name = class_names[label]
        if class_name in benign_classes:
            binary_labels_true.append('Benign')
        elif class_name in malignant_classes:
            binary_labels_true.append('Malignant')
        else:
            # 如果有未知类别，默认为Benign
            binary_labels_true.append('Benign')
    
    for pred in all_preds:
        class_name = class_names[pred]
        if class_name in benign_classes:
            binary_labels_pred.append('Benign')
        elif class_name in malignant_classes:
            binary_labels_pred.append('Malignant')
        else:
            binary_labels_pred.append('Benign')
    
    # 计算8分类和二分类指标
    metrics = calculate_metrics(all_labels, all_preds, class_names, 
                                binary_labels_true, binary_labels_pred)
    
    # 保存混淆矩阵
    if config['results'].get('plot_confusion_matrix', True):
        cm_path = os.path.join(
            config['results']['save_dir'],
            'confusion_matrix.png'
        )
        plot_confusion_matrix(all_labels, all_preds, class_names, save_path=cm_path)
        
        # 归一化版本
        cm_norm_path = os.path.join(
            config['results']['save_dir'],
            'confusion_matrix_normalized.png'
        )
        plot_confusion_matrix(
            all_labels, all_preds, class_names, 
            save_path=cm_norm_path, normalize=True
        )
    
    # 保存预测结果
    if config['results'].get('save_predictions', True):
        # 获取所有图片路径
        image_paths = [test_dataset.df.iloc[i]['path'] for i in range(len(test_dataset))]
        
        pred_path = os.path.join(
            config['results']['save_dir'],
            'predictions.csv'
        )
        save_predictions(
            all_labels, all_preds, all_probs, 
            image_paths, class_names, pred_path
        )
    
    # 保存指标到TXT文件（便于阅读）
    metrics_txt_path = os.path.join(
        config['results']['save_dir'],
        'test_metrics.txt'
    )
    os.makedirs(os.path.dirname(metrics_txt_path), exist_ok=True)
    with open(metrics_txt_path, 'w', encoding='utf-8') as f:
        f.write(f"{'='*60}\n")
        f.write(f"实验名称: {config['experiment_name']}\n")
        f.write(f"实验组: {config['group']}\n")
        f.write(f"模型: {config['model']['name']}\n")
        f.write(f"Checkpoint: {checkpoint_path}\n")
        f.write(f"{'='*60}\n\n")
        
        f.write(f"测试集整体表现:\n")
        f.write(f"{'-'*60}\n")
        f.write(f"Test Loss: {test_loss:.4f}\n")
        f.write(f"Test Accuracy: {test_acc:.2f}%\n\n")
        
        f.write(f"8分类详细指标 (主要用于论文对比):\n")
        f.write(f"{'-'*60}\n")
        f.write(f"{'Accuracy':<30s}: {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)\n")
        f.write(f"{'F1-score (Macro)':<30s}: {metrics['f1_macro']:.4f} ⭐ 主指标\n")
        f.write(f"{'F1-score (Weighted)':<30s}: {metrics['f1_weighted']:.4f}\n")
        f.write(f"{'Precision (Macro)':<30s}: {metrics['precision_macro']:.4f}\n")
        f.write(f"{'Precision (Weighted)':<30s}: {metrics['precision_weighted']:.4f}\n")
        f.write(f"{'Recall (Macro)':<30s}: {metrics['recall_macro']:.4f}\n")
        f.write(f"{'Recall (Weighted)':<30s}: {metrics['recall_weighted']:.4f}\n")
        
        # 添加二分类指标
        if 'binary_accuracy' in metrics:
            f.write(f"\n二分类指标 (Benign vs Malignant):\n")
            f.write(f"{'-'*60}\n")
            f.write(f"{'Binary Accuracy':<30s}: {metrics['binary_accuracy']:.4f} ({metrics['binary_accuracy']*100:.2f}%)\n")
            f.write(f"{'Binary F1-score':<30s}: {metrics['binary_f1']:.4f}\n")
            f.write(f"{'Binary Precision':<30s}: {metrics['binary_precision']:.4f}\n")
            f.write(f"{'Binary Recall':<30s}: {metrics['binary_recall']:.4f}\n")
    
    # 保存指标到JSON文件（便于程序读取和对比）
    metrics_json_path = os.path.join(
        config['results']['save_dir'],
        'test_metrics.json'
    )
    
    # 加载训练信息（如果有）
    model_info_path = os.path.join(config['results']['save_dir'], 'model_info.json')
    if os.path.exists(model_info_path):
        with open(model_info_path, 'r') as f:
            model_info = json.load(f)
    else:
        model_info = {}
    
    # 合并测试结果
    test_results = {
        'experiment_name': config['experiment_name'],
        'group': config['group'],
        'model_name': config['model']['name'],
        'checkpoint': checkpoint_path,
        'test_loss': float(test_loss),
        'test_accuracy': float(test_acc),
        'metrics': {
            'accuracy': float(metrics['accuracy']),
            'f1_macro': float(metrics['f1_macro']),
            'f1_weighted': float(metrics['f1_weighted']),
            'precision_macro': float(metrics['precision_macro']),
            'precision_weighted': float(metrics['precision_weighted']),
            'recall_macro': float(metrics['recall_macro']),
            'recall_weighted': float(metrics['recall_weighted'])
        },
        'model_info': model_info
    }
    
    # 添加二分类指标（如果存在）
    if 'binary_accuracy' in metrics:
        test_results['binary_metrics'] = {
            'binary_accuracy': float(metrics['binary_accuracy']),
            'binary_f1': float(metrics['binary_f1']),
            'binary_precision': float(metrics['binary_precision']),
            'binary_recall': float(metrics['binary_recall'])
        }
    
    with open(metrics_json_path, 'w') as f:
        json.dump(test_results, f, indent=4)
    
    print(f"\n✓ Results saved to {config['results']['save_dir']}")
    print(f"  - {metrics_txt_path}")
    print(f"  - {metrics_json_path}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test cancer classification model")
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help='Path to configuration YAML file'
    )
    parser.add_argument(
        '--checkpoint',
        type=str,
        default=None,
        help='Path to model checkpoint (default: use best_model.pth from config)'
    )
    
    args = parser.parse_args()
    main(args)

