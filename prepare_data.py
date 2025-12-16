    ·       """
数据准备脚本
用于解压数据集并进行划分
"""
import os
import argparse
from data.data_split import split_dataset


def main(args):
    print("="*60)
    print("数据准备脚本")
    print("="*60)
    
    # 检查数据集是否存在
    if not os.path.exists(args.dataset_root):
        print(f"\n错误: 数据集目录不存在: {args.dataset_root}")
        print("请先解压 dataset_cancer_v1.rar 文件")
        return
    
    print(f"\n✓ 找到数据集目录: {args.dataset_root}")
    
    # 划分数据集
    print("\n开始划分数据集...")
    train_df, val_df, test_df = split_dataset(
        dataset_root=args.dataset_root,
        output_dir=args.output_dir,
        test_size=args.test_size,
        val_size=args.val_size,
        random_state=args.seed
    )
    
    print("\n" + "="*60)
    print("数据准备完成！")
    print("="*60)
    print(f"\n生成的CSV文件:")
    print(f"  - {os.path.join(args.output_dir, 'train_split.csv')}")
    print(f"  - {os.path.join(args.output_dir, 'val_split.csv')}")
    print(f"  - {os.path.join(args.output_dir, 'test_split.csv')}")
    print(f"\n接下来请:")
    print(f"  1. 检查生成的CSV文件")
    print(f"  2. 修改configs目录下的配置文件，设置正确的数据路径")
    print(f"  3. 运行训练脚本开始实验")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="准备并划分数据集")
    parser.add_argument(
        '--dataset_root',
        type=str,
        default='dataset_cancer_v1',
        help='数据集根目录'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='./',
        help='输出CSV文件的目录'
    )
    parser.add_argument(
        '--test_size',
        type=float,
        default=0.15,
        help='测试集比例'
    )
    parser.add_argument(
        '--val_size',
        type=float,
        default=0.176,
        help='验证集比例（相对于train+val）'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='随机种子'
    )
    
    args = parser.parse_args()
    main(args)

