"""
结果分析脚本
汇总所有实验组的结果并进行对比分析
（注意：推荐使用新的 compare_experiments.py 脚本获得更详细的对比）
"""
import os
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json


def load_experiment_results_json(metrics_file):
    """从JSON文件加载实验结果（新格式）"""
    if not os.path.exists(metrics_file):
        return None
    
    try:
        with open(metrics_file, 'r') as f:
            data = json.load(f)
        return data
    except:
        return None


def parse_metrics_file(metrics_file):
    """解析测试指标文件（兼容旧格式）"""
    # 优先尝试JSON格式
    json_file = metrics_file.replace('.txt', '.json')
    data = load_experiment_results_json(json_file)
    
    if data:
        # 提取关键指标
        metrics = {
            'Test Accuracy': data.get('test_accuracy', 0),
            'accuracy': data['metrics']['accuracy'],
            'f1_macro': data['metrics']['f1_macro'],
            'f1_weighted': data['metrics']['f1_weighted'],
            'precision_macro': data['metrics']['precision_macro'],
            'recall_macro': data['metrics']['recall_macro']
        }
        return metrics
    
    # 回退到解析TXT文件
    if not os.path.exists(metrics_file):
        return None
    
    metrics = {}
    with open(metrics_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        for line in lines:
            if ':' in line:
                key, value = line.split(':', 1)
                key = key.strip()
                value = value.strip()
                
                # 提取数值
                try:
                    if '%' in value:
                        value = float(value.replace('%', ''))
                    else:
                        # 移除可能的注释
                        value = value.split()[0]
                        value = float(value)
                    metrics[key] = value
                except:
                    pass
    
    return metrics


def collect_all_results(results_base_dir='results'):
    """收集所有实验组的结果"""
    groups = [
        'group1_cnn',
        'group2_ctrans_linear_frozen',
        'group3_ctrans_mlp_frozen',
        'group4_ctrans_linear_finetune',
        'group5_imagenet_linear_frozen',
        'group6_imagenet_mlp_frozen',
        'group7_imagenet_linear_finetune'
    ]
    
    results = []
    
    for group in groups:
        metrics_file = os.path.join(results_base_dir, group, 'test_metrics.txt')
        metrics = parse_metrics_file(metrics_file)
        
        if metrics:
            result = {
                'Group': group,
                'Test Accuracy': metrics.get('Test Accuracy', None),
                'Test Loss': metrics.get('Test Loss', None),
                'accuracy': metrics.get('accuracy', None),
                'precision_macro': metrics.get('precision_macro', None),
                'recall_macro': metrics.get('recall_macro', None),
                'f1_macro': metrics.get('f1_macro', None),
                'precision_weighted': metrics.get('precision_weighted', None),
                'recall_weighted': metrics.get('recall_weighted', None),
                'f1_weighted': metrics.get('f1_weighted', None),
            }
            results.append(result)
    
    return pd.DataFrame(results)


def plot_comparison(df, save_path='results/comparison.png'):
    """绘制各组对比图"""
    if df.empty:
        print("没有找到可用的结果数据")
        return
    
    # 设置中文字体（可选）
    plt.rcParams['font.sans-serif'] = ['Arial']
    plt.rcParams['axes.unicode_minus'] = False
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 准确率对比
    ax1 = axes[0, 0]
    df_sorted = df.sort_values('Test Accuracy', ascending=False)
    colors = sns.color_palette('viridis', len(df_sorted))
    bars1 = ax1.barh(df_sorted['Group'], df_sorted['Test Accuracy'], color=colors)
    ax1.set_xlabel('Accuracy (%)', fontsize=12)
    ax1.set_title('Test Accuracy Comparison', fontsize=14, fontweight='bold')
    ax1.grid(axis='x', alpha=0.3)
    
    # 添加数值标签
    for i, bar in enumerate(bars1):
        width = bar.get_width()
        ax1.text(width, bar.get_y() + bar.get_height()/2, 
                f'{width:.2f}%', ha='left', va='center', fontsize=10)
    
    # F1 Score对比
    ax2 = axes[0, 1]
    df_sorted = df.sort_values('f1_macro', ascending=False)
    bars2 = ax2.barh(df_sorted['Group'], df_sorted['f1_macro'], color=colors)
    ax2.set_xlabel('F1 Score (Macro)', fontsize=12)
    ax2.set_title('F1 Score (Macro) Comparison', fontsize=14, fontweight='bold')
    ax2.grid(axis='x', alpha=0.3)
    
    for i, bar in enumerate(bars2):
        width = bar.get_width()
        ax2.text(width, bar.get_y() + bar.get_height()/2, 
                f'{width:.4f}', ha='left', va='center', fontsize=10)
    
    # Precision对比
    ax3 = axes[1, 0]
    df_sorted = df.sort_values('precision_macro', ascending=False)
    bars3 = ax3.barh(df_sorted['Group'], df_sorted['precision_macro'], color=colors)
    ax3.set_xlabel('Precision (Macro)', fontsize=12)
    ax3.set_title('Precision (Macro) Comparison', fontsize=14, fontweight='bold')
    ax3.grid(axis='x', alpha=0.3)
    
    for i, bar in enumerate(bars3):
        width = bar.get_width()
        ax3.text(width, bar.get_y() + bar.get_height()/2, 
                f'{width:.4f}', ha='left', va='center', fontsize=10)
    
    # Recall对比
    ax4 = axes[1, 1]
    df_sorted = df.sort_values('recall_macro', ascending=False)
    bars4 = ax4.barh(df_sorted['Group'], df_sorted['recall_macro'], color=colors)
    ax4.set_xlabel('Recall (Macro)', fontsize=12)
    ax4.set_title('Recall (Macro) Comparison', fontsize=14, fontweight='bold')
    ax4.grid(axis='x', alpha=0.3)
    
    for i, bar in enumerate(bars4):
        width = bar.get_width()
        ax4.text(width, bar.get_y() + bar.get_height()/2, 
                f'{width:.4f}', ha='left', va='center', fontsize=10)
    
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ 对比图保存到: {save_path}")
    plt.close()


def main(args):
    print("="*60)
    print("实验结果汇总分析")
    print("="*60)
    
    # 收集结果
    df = collect_all_results(args.results_dir)
    
    if df.empty:
        print("\n未找到任何实验结果。")
        print("请先运行实验并进行测试。")
        return
    
    # 打印汇总表格
    print("\n" + "="*60)
    print("所有实验组结果汇总")
    print("="*60)
    print(df.to_string(index=False))
    
    # 保存为CSV
    summary_path = os.path.join(args.results_dir, 'summary.csv')
    df.to_csv(summary_path, index=False)
    print(f"\n✓ 汇总表格保存到: {summary_path}")
    
    # 找出最佳模型
    best_acc_idx = df['Test Accuracy'].idxmax()
    best_f1_idx = df['f1_macro'].idxmax()
    
    print("\n" + "="*60)
    print("最佳模型")
    print("="*60)
    print(f"最高准确率: {df.loc[best_acc_idx, 'Group']} ({df.loc[best_acc_idx, 'Test Accuracy']:.2f}%)")
    print(f"最高F1分数: {df.loc[best_f1_idx, 'Group']} ({df.loc[best_f1_idx, 'f1_macro']:.4f})")
    
    # 绘制对比图
    if args.plot:
        print("\n生成对比图...")
        comparison_path = os.path.join(args.results_dir, 'comparison.png')
        plot_comparison(df, save_path=comparison_path)
    
    print("\n" + "="*60)
    print("分析完成！")
    print("="*60 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="分析所有实验组的结果")
    parser.add_argument(
        '--results_dir',
        type=str,
        default='results',
        help='结果保存目录'
    )
    parser.add_argument(
        '--plot',
        action='store_true',
        help='是否绘制对比图'
    )
    
    args = parser.parse_args()
    main(args)

