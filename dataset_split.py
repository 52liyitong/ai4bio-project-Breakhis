import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
import os
import glob
import numpy as np

# 1. 读取所有图片路径
# 使用BreaKHis_v1数据集（8个类别）
dataset_root = "BreaKHis_v1/BreaKHis_v1/histology_slides/breast"
# 递归搜索所有PNG图片
all_image_paths = glob.glob(os.path.join(dataset_root, "**", "*.png"), recursive=True)

data = []
for path in all_image_paths:
    filename = os.path.basename(path)
    # 解析文件名，提取关键信息
    # 示例文件名: SOB_B_TA-14-16184-100-031.png
    # 格式：SOB_[良恶性]_[类别缩写]-[编号]-[病人ID]-[倍数]-[图片序号].png
    
    # 分割文件名
    parts = filename.replace('.png', '').split('-')
    
    # 提取病人ID (Patient ID) - 关键：同一病人不能跨数据集
    # parts[0]: SOB_B_TA 或类似
    # parts[1]: 14 (编号)
    # parts[2]: 16184 (病人ID)
    # parts[3]: 100 (倍数)
    # parts[4]: 031 (图片序号)
    if len(parts) >= 4:
        # 使用第3个部分作为病人ID（如16184）
        patient_id = parts[2]
        # 倍数
        mag = parts[3]
    else:
        # 如果格式不符，使用整个文件名前缀作为ID
        patient_id = parts[0] if len(parts) > 0 else filename
        mag = "unknown"
    
    # 提取类别 (Class) - 从路径中提取类别名
    # 新数据集路径格式：.../breast/[benign|malignant]/SOB/[类别]/[病人文件夹]/[倍数]/图片.png
    path_parts = path.split(os.sep)
    
    # 找到SOB的位置，类别在SOB之后
    try:
        sob_index = path_parts.index('SOB')
        label = path_parts[sob_index + 1]  # 类别名，如 tubular_adenoma
    except (ValueError, IndexError):
        # 如果找不到SOB，尝试使用倒数第3个目录（倍数文件夹的上上级）
        label = path_parts[-3] if len(path_parts) >= 3 else "unknown"
    
    # 二分类标签 (Benign良性 / Malignant恶性)
    # 从路径中判断：如果路径包含'benign'则为良性，包含'malignant'则为恶性
    if 'benign' in path.lower():
        binary_label = "Benign"
    elif 'malignant' in path.lower():
        binary_label = "Malignant"
    else:
        # 备用方案：从文件名判断
        binary_label = "Benign" if "_B_" in filename else "Malignant"
    
    # 提取倍数文件夹（40X, 100X, 200X, 400X）
    magnification_folder = os.path.basename(os.path.dirname(path))
    
    data.append({
        "path": path,
        "filename": filename,
        "patient_id": patient_id,
        "class": label,
        "binary_label": binary_label,
        "magnification": mag,
        "magnification_folder": magnification_folder
    })

df = pd.DataFrame(data)

# 只保留100倍放大下的数据集
print("="*60)
print("过滤前数据集统计信息")
print("="*60)
print(f"总图片数: {len(df)}")
print(f"总病人数: {df['patient_id'].nunique()}")
print(f"\n倍数分布:")
print(df['magnification_folder'].value_counts().sort_index())

# 过滤：只保留100X的数据
df = df[df['magnification_folder'] == '100X'].copy()

if len(df) == 0:
    raise ValueError("未找到100X倍数的数据！请检查数据集路径和文件结构。")

print("\n" + "="*60)
print("过滤后数据集统计信息（仅100X）")
print("="*60)
print(f"总图片数: {len(df)}")
print(f"总病人数: {df['patient_id'].nunique()}")
print(f"\n8个类别分布:")
print(df['class'].value_counts().sort_index())
print(f"\n二分类分布:")
print(df['binary_label'].value_counts())
print(f"\n倍数分布:")
print(df['magnification_folder'].value_counts().sort_index())

# ---------------------------------------------------------
# 2. 开始划分 (Train / Val / Test)
# 关键：按病人ID划分，确保同一病人的所有图像都在同一个集合中
# ---------------------------------------------------------

# 获取所有唯一的病人ID
all_patients = df['patient_id'].unique()
n_patients = len(all_patients)

print(f"\n准备划分 {n_patients} 个病人的数据...")

# 按病人ID划分（保证同一病人不跨集合）
np.random.seed(42)
shuffled_patients = np.random.permutation(all_patients)

# 计算划分点：15%测试集，15%验证集，70%训练集
n_test = max(1, int(n_patients * 0.15))
n_val = max(1, int(n_patients * 0.15))
n_train = n_patients - n_test - n_val

# 确保训练集至少有一个病人
if n_train < 1:
    n_train = 1
    n_val = max(0, n_patients - n_train - n_test)

test_patients = set(shuffled_patients[:n_test])
val_patients = set(shuffled_patients[n_test:n_test+n_val])
train_patients = set(shuffled_patients[n_test+n_val:])

print(f"训练集病人数: {len(train_patients)}")
print(f"验证集病人数: {len(val_patients)}")
print(f"测试集病人数: {len(test_patients)}")

# 根据病人ID划分数据（同一病人的所有图像都在同一个集合中）
train_df = df[df['patient_id'].isin(train_patients)].copy()
val_df = df[df['patient_id'].isin(val_patients)].copy()
test_df = df[df['patient_id'].isin(test_patients)].copy()

# 打乱顺序
train_df = train_df.sample(frac=1, random_state=42).reset_index(drop=True)
if len(val_df) > 0:
    val_df = val_df.sample(frac=1, random_state=42).reset_index(drop=True)
if len(test_df) > 0:
    test_df = test_df.sample(frac=1, random_state=42).reset_index(drop=True)

# ---------------------------------------------------------
# 3. 验证分布 (Sanity Check)
# ---------------------------------------------------------
def print_stats(name, dataframe):
    print(f"\n{'='*60}")
    print(f"{name} Set 统计")
    print(f"{'='*60}")
    print(f"图片数: {len(dataframe)}")
    print(f"病人数: {dataframe['patient_id'].nunique()}")
    print(f"\n8分类分布:")
    print(dataframe['class'].value_counts().sort_index())
    print(f"\n二分类分布:")
    print(dataframe['binary_label'].value_counts())
    print(f"比例: {dataframe['binary_label'].value_counts(normalize=True).to_dict()}")

print_stats("Train", train_df)
print_stats("Validation", val_df)
print_stats("Test", test_df)

# 验证病人ID不重叠
train_patients = set(train_df['patient_id'].unique())
val_patients = set(val_df['patient_id'].unique())
test_patients = set(test_df['patient_id'].unique())

print(f"\n{'='*60}")
print("数据泄露检查")
print(f"{'='*60}")
overlap_train_val = train_patients & val_patients
overlap_train_test = train_patients & test_patients
overlap_val_test = val_patients & test_patients

if len(overlap_train_val) > 0:
    print(f"⚠️  警告：训练集和验证集有 {len(overlap_train_val)} 个重叠病人ID")
else:
    print("✓ 训练集和验证集无病人ID重叠")

if len(overlap_train_test) > 0:
    print(f"⚠️  警告：训练集和测试集有 {len(overlap_train_test)} 个重叠病人ID")
else:
    print("✓ 训练集和测试集无病人ID重叠")

if len(overlap_val_test) > 0:
    print(f"⚠️  警告：验证集和测试集有 {len(overlap_val_test)} 个重叠病人ID")
else:
    print("✓ 验证集和测试集无病人ID重叠")

# 4. 保存为CSV，以后训练直接读CSV
# 文件名添加40X标识，避免覆盖原有的划分文件
train_df.to_csv("train_split_100x.csv", index=False)
val_df.to_csv("val_split_100x.csv", index=False)
test_df.to_csv("test_split_100x.csv", index=False)

print(f"\n{'='*60}")
print("✓ 数据集划分完成！（仅100X倍数）")
print(f"{'='*60}")
print(f"已生成文件:")
print(f"  - train_split_100x.csv ({len(train_df)} 张图片)")
print(f"  - val_split_100x.csv ({len(val_df)} 张图片)")
print(f"  - test_split_100x.csv ({len(test_df)} 张图片)")
print(f"\n注意：同一病人的所有图像都保证在同一个集合中，避免数据泄漏。")
print(f"\n接下来请运行训练代码。")