"""
实验结果对比脚本
汇总并对比所有7个实验组的结果，生成实验报告表格
"""
import os
import json
import pandas as pd
import argparse


def load_experiment_results(results_dir='results'):
    """加载所有实验组的结果"""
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
        json_path = os.path.join(results_dir, group, 'test_metrics.json')
        
        if not os.path.exists(json_path):
            print(f"⚠️  警告：{group} 的结果文件不存在，跳过")
            continue
        
        try:
            with open(json_path, 'r') as f:
                data = json.load(f)
            
            # 提取关键信息
            result = {
                'Group': group,
                'Experiment': data.get('experiment_name', 'N/A'),
                'Model': data.get('model_name', 'N/A'),
                
                # 模型信息
                'Total Params': data.get('model_info', {}).get('total_parameters', 'N/A'),
                'Trainable Params': data.get('model_info', {}).get('trainable_parameters', 'N/A'),
                'Training Time': data.get('model_info', {}).get('training_time_formatted', 'N/A'),
                'Training Time (s)': data.get('model_info', {}).get('training_time_seconds', 'N/A'),
                
                # 8分类测试指标
                'Accuracy (%)': data['metrics']['accuracy'] * 100,
                'F1-Macro': data['metrics']['f1_macro'],
                'F1-Weighted': data['metrics']['f1_weighted'],
                'Precision-Macro': data['metrics']['precision_macro'],
                'Precision-Weighted': data['metrics']['precision_weighted'],
                'Recall-Macro': data['metrics']['recall_macro'],
                'Recall-Weighted': data['metrics']['recall_weighted'],
                'Test Loss': data.get('test_loss', 'N/A')
            }
            
            # 添加二分类指标（如果存在）
            if 'binary_metrics' in data:
                result['Binary Accuracy (%)'] = data['binary_metrics']['binary_accuracy'] * 100
                result['Binary F1'] = data['binary_metrics']['binary_f1']
                result['Binary Precision'] = data['binary_metrics']['binary_precision']
                result['Binary Recall'] = data['binary_metrics']['binary_recall']
            
            results.append(result)
            
        except Exception as e:
            print(f"❌ 读取 {group} 结果时出错: {e}")
            continue
    
    return pd.DataFrame(results)


def print_comparison_table(df):
    """打印对比表格"""
    if df.empty:
        print("没有找到任何实验结果")
        return
    
    print("\n" + "="*120)
    print("实验结果汇总对比")
    print("="*120)
    
    # 基本信息
    print("\n【基本信息】")
    print(df[['Group', 'Experiment', 'Model']].to_string(index=False))
    
    # 模型规模
    print("\n【模型规模】")
    print(df[['Group', 'Total Params', 'Trainable Params', 'Training Time']].to_string(index=False))
    
    # 主要指标（按F1-Macro排序）
    print("\n【8分类主要指标】(按 F1-Macro 排序)")
    df_sorted = df.sort_values('F1-Macro', ascending=False)
    print(df_sorted[['Group', 'Accuracy (%)', 'F1-Macro', 'Precision-Macro', 'Recall-Macro']].to_string(index=False))
    
    # 二分类指标（如果存在）
    if 'Binary Accuracy (%)' in df.columns:
        print("\n【二分类指标 (Benign vs Malignant)】(按 Binary Accuracy 排序)")
        df_binary_sorted = df.sort_values('Binary Accuracy (%)', ascending=False)
        print(df_binary_sorted[['Group', 'Binary Accuracy (%)', 'Binary F1', 'Binary Precision', 'Binary Recall']].to_string(index=False))
    
    # 最佳模型
    print("\n" + "="*120)
    print("【最佳模型】")
    best_f1_idx = df['F1-Macro'].idxmax()
    best_acc_idx = df['Accuracy (%)'].idxmax()
    
    print(f"\n🏆 最高 F1-Macro: {df.loc[best_f1_idx, 'Group']}")
    print(f"   F1-Macro: {df.loc[best_f1_idx, 'F1-Macro']:.4f}")
    print(f"   Accuracy: {df.loc[best_f1_idx, 'Accuracy (%)']:.2f}%")
    
    print(f"\n🏆 最高 Accuracy: {df.loc[best_acc_idx, 'Group']}")
    print(f"   Accuracy: {df.loc[best_acc_idx, 'Accuracy (%)']:.2f}%")
    print(f"   F1-Macro: {df.loc[best_acc_idx, 'F1-Macro']:.4f}")
    
    print("\n" + "="*120)


def save_comparison_report(df, output_dir='results'):
    """保存对比报告"""
    if df.empty:
        return
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存为CSV
    csv_path = os.path.join(output_dir, 'experiments_comparison.csv')
    df.to_csv(csv_path, index=False)
    print(f"\n✓ CSV报告已保存: {csv_path}")
    
    # 保存为格式化的文本报告
    txt_path = os.path.join(output_dir, 'experiments_comparison.txt')
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write("="*120 + "\n")
        f.write("癌症分类实验结果汇总报告\n")
        f.write("="*120 + "\n\n")
        
        f.write("【实验配置】\n")
        f.write("任务: 8分类（癌症病理图像分类）\n")
        f.write("评估指标: F1-score (Macro Average) 作为主要对比指标\n")
        f.write("数据集: BreakHis (8类)\n\n")
        
        f.write("【实验组说明】\n")
        f.write("Group 1: Simple CNN (Baseline)\n")
        f.write("Group 2: CTransPath + Linear + Frozen\n")
        f.write("Group 3: CTransPath + MLP + Frozen\n")
        f.write("Group 4: CTransPath + Linear + Fine-tuning\n")
        f.write("Group 5: ImageNet + Linear + Frozen\n")
        f.write("Group 6: ImageNet + MLP + Frozen\n")
        f.write("Group 7: ImageNet + Linear + Fine-tuning\n\n")
        
        f.write("="*120 + "\n")
        f.write("【详细结果】\n")
        f.write("="*120 + "\n\n")
        
        # 按F1-Macro排序
        df_sorted = df.sort_values('F1-Macro', ascending=False)
        
        for idx, row in df_sorted.iterrows():
            f.write(f"Rank {idx+1}: {row['Group']}\n")
            f.write(f"  Experiment: {row['Experiment']}\n")
            f.write(f"  Model: {row['Model']}\n")
            f.write(f"  Parameters: {row['Total Params']:,} (Trainable: {row['Trainable Params']:,})\n")
            f.write(f"  Training Time: {row['Training Time']}\n")
            f.write(f"  Accuracy: {row['Accuracy (%)']:.2f}%\n")
            f.write(f"  F1-Macro: {row['F1-Macro']:.4f} ⭐\n")
            f.write(f"  Precision-Macro: {row['Precision-Macro']:.4f}\n")
            f.write(f"  Recall-Macro: {row['Recall-Macro']:.4f}\n")
            f.write("\n")
        
        # 最佳模型
        best_f1_idx = df['F1-Macro'].idxmax()
        f.write("="*120 + "\n")
        f.write("【结论】\n")
        f.write("="*120 + "\n")
        f.write(f"最佳模型（F1-Macro）: {df.loc[best_f1_idx, 'Group']}\n")
        f.write(f"  F1-Macro: {df.loc[best_f1_idx, 'F1-Macro']:.4f}\n")
        f.write(f"  Accuracy: {df.loc[best_f1_idx, 'Accuracy (%)']:.2f}%\n")
        f.write(f"  训练时间: {df.loc[best_f1_idx, 'Training Time']}\n")
        f.write(f"  参数量: {df.loc[best_f1_idx, 'Total Params']:,}\n")
    
    print(f"✓ 文本报告已保存: {txt_path}")
    
    # 保存为LaTeX表格（便于写论文）
    latex_path = os.path.join(output_dir, 'experiments_comparison_latex.txt')
    with open(latex_path, 'w', encoding='utf-8') as f:
        f.write("% LaTeX表格代码 - 可直接复制到论文中\n\n")
        f.write("\\begin{table}[htbp]\n")
        f.write("\\centering\n")
        f.write("\\caption{实验结果对比}\n")
        f.write("\\begin{tabular}{lcccccc}\n")
        f.write("\\hline\n")
        f.write("Group & Model & Params & Accuracy & F1-Macro & Precision & Recall \\\\\n")
        f.write("\\hline\n")
        
        for idx, row in df_sorted.iterrows():
            params_m = row['Total Params'] / 1e6
            f.write(f"{row['Group'].replace('_', '\\_')} & ")
            f.write(f"{row['Model']} & ")
            f.write(f"{params_m:.1f}M & ")
            f.write(f"{row['Accuracy (%)']:.2f}\\% & ")
            f.write(f"{row['F1-Macro']:.4f} & ")
            f.write(f"{row['Precision-Macro']:.4f} & ")
            f.write(f"{row['Recall-Macro']:.4f} \\\\\n")
        
        f.write("\\hline\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")
    
    print(f"✓ LaTeX表格已保存: {latex_path}")


def main(args):
    print("="*120)
    print("实验结果汇总与对比")
    print("="*120)
    
    # 加载结果
    df = load_experiment_results(args.results_dir)
    
    if df.empty:
        print("\n未找到任何实验结果。请先运行实验并进行测试。")
        return
    
    # 打印对比表格
    print_comparison_table(df)
    
    # 保存报告
    if args.save:
        save_comparison_report(df, args.results_dir)
    
    print("\n" + "="*120)
    print("✓ 对比完成！")
    print("="*120)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="对比所有实验组的结果")
    parser.add_argument(
        '--results_dir',
        type=str,
        default='results',
        help='结果目录'
    )
    parser.add_argument(
        '--save',
        action='store_true',
        default=True,
        help='是否保存报告文件'
    )
    
    args = parser.parse_args()
    main(args)

