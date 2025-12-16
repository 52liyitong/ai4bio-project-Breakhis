"""
数据集划分模块
根据病人ID进行分组划分，确保同一病人的图片不会跨数据集
"""
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
import os
import glob


def split_dataset(dataset_root, output_dir="./", test_size=0.15, val_size=0.176, random_state=42):
    """
    根据病人ID划分数据集为训练集、验证集和测试集
    
    Args:
        dataset_root: 数据集根目录
        output_dir: 输出CSV文件的目录
        test_size: 测试集比例
        val_size: 验证集比例（相对于train+val的比例）
        random_state: 随机种子
    
    Returns:
        train_df, val_df, test_df: 三个DataFrame
    """
    print(f"正在从 {dataset_root} 读取图片...")
    
    # 1. 读取所有图片路径
    all_image_paths = glob.glob(os.path.join(dataset_root, "**", "*.png"), recursive=True)
    
    if len(all_image_paths) == 0:
        raise ValueError(f"在 {dataset_root} 中未找到任何PNG图片！")
    
    data = []
    for path in all_image_paths:
        filename = os.path.basename(path)
        # 解析文件名，提取关键信息
        # 示例文件名: SOB_B_TA-14-4659-40-001.png
        parts = filename.split('-')
        
        # 提取病人ID (Patient ID)
        # 根据BreaKHis格式，病人ID通常是第二部分组合，如 '14-4659'
        if len(parts) >= 3:
            patient_id = parts[1] + "-" + parts[2]
        else:
            # 如果文件名格式不符合预期，使用文件名作为patient_id
            patient_id = filename.split('.')[0]
        
        # 提取类别 (Class) - 假设父文件夹的名字就是类别
        label = os.path.basename(os.path.dirname(path))
        
        # 二分类标签 (Binary)
        binary_label = "Benign" if "B_" in filename else "Malignant"
        
        # 倍数 (Magnification)
        mag = parts[3] if len(parts) > 3 else "unknown"
        
        data.append({
            "path": path,
            "patient_id": patient_id,
            "class": label,
            "binary_label": binary_label,
            "magnification": mag,
            "filename": filename
        })
    
    df = pd.DataFrame(data)
    
    print(f"总图片数: {len(df)}")
    print(f"总病人数: {df['patient_id'].nunique()}")
    print(f"类别分布:\n{df['class'].value_counts()}")
    
    # ---------------------------------------------------------
    # 2. 开始划分 (Train / Val / Test)
    # 使用 GroupShuffleSplit 保证同一个 patient_id 不会跨越数据集
    # ---------------------------------------------------------
    
    # 第一刀：切分出 Test Set
    splitter_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_val_idx, test_idx = next(splitter_test.split(df, groups=df['patient_id']))
    
    train_val_df = df.iloc[train_val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)
    
    # 第二刀：从剩下的里面切分出 Validation Set
    splitter_val = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=random_state)
    train_idx, val_idx = next(splitter_val.split(train_val_df, groups=train_val_df['patient_id']))
    
    train_df = train_val_df.iloc[train_idx].reset_index(drop=True)
    val_df = train_val_df.iloc[val_idx].reset_index(drop=True)
    
    # ---------------------------------------------------------
    # 3. 验证分布 (Sanity Check)
    # ---------------------------------------------------------
    print_stats("Train", train_df)
    print_stats("Validation", val_df)
    print_stats("Test", test_df)
    
    # 检查是否有病人ID重叠
    train_patients = set(train_df['patient_id'].unique())
    val_patients = set(val_df['patient_id'].unique())
    test_patients = set(test_df['patient_id'].unique())
    
    assert len(train_patients & val_patients) == 0, "训练集和验证集有病人ID重叠！"
    assert len(train_patients & test_patients) == 0, "训练集和测试集有病人ID重叠！"
    assert len(val_patients & test_patients) == 0, "验证集和测试集有病人ID重叠！"
    print("\n✓ 数据划分验证通过：各数据集病人ID无重叠")
    
    # 4. 保存为CSV
    os.makedirs(output_dir, exist_ok=True)
    train_path = os.path.join(output_dir, "train_split.csv")
    val_path = os.path.join(output_dir, "val_split.csv")
    test_path = os.path.join(output_dir, "test_split.csv")
    
    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    print(f"\n✓ 数据集划分完成！CSV文件已保存到 {output_dir}")
    
    return train_df, val_df, test_df


def print_stats(name, dataframe):
    """打印数据集统计信息"""
    print(f"\n--- {name} Set ---")
    print(f"Images: {len(dataframe)}")
    print(f"Patients: {dataframe['patient_id'].nunique()}")
    print("Class Distribution:")
    print(dataframe['class'].value_counts())
    print("Binary Label Distribution:")
    print(dataframe['binary_label'].value_counts(normalize=True))


if __name__ == "__main__":
    # 使用示例
    dataset_root = "path/to/your/dataset"  # 修改为实际路径
    split_dataset(dataset_root, output_dir="./")

