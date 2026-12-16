import os
import shutil
from random import random

def split_dataset(source_path, target_path, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1):
    """
    数据集划分, 将数据集划分为训练集、验证集、测试集
    :param source_path: 数据集路径
    :param target_path: 目标路径
    :param train_ratio: 训练集比例
    :param val_ratio: 验证集比例
    :param test_ratio: 测试集比例
    :return: None
    """
    # 1. 创建训练集、验证集、测试集文件夹
    train_images_path = os.path.join(target_path, 'train', 'images')
    val_images_path = os.path.join(target_path, 'val', 'images')
    test_images_path = os.path.join(target_path, 'test', 'images')
    train_labels_path = os.path.join(target_path, 'train', 'labels')
    val_labels_path = os.path.join(target_path, 'val', 'labels')
    test_labels_path = os.path.join(target_path, 'test', 'labels')
    os.makedirs(train_images_path, exist_ok=True)
    os.makedirs(val_images_path, exist_ok=True)
    os.makedirs(test_images_path, exist_ok=True)
    os.makedirs(train_labels_path, exist_ok=True)
    os.makedirs(val_labels_path, exist_ok=True)
    os.makedirs(test_labels_path, exist_ok=True)

    # 2. 遍历源数据集，将图片复制到目标文件夹
    for root, dirs, files in os.walk(source_path):
        for file in files:
            if file.endswith('.jpg') or file.endswith('.png'):
                file_path = os.path.join(root, file)
                if os.path.isfile(file_path):
                    print(f"拷贝{file_path}到目标文件夹")
                    # 随机划分图片到训练集、验证集、测试集
                    if random() < train_ratio:
                        shutil.copy(file_path, os.path.join(train_images_path, file))
                        # 拷贝标签文件
                        label_file = file_path.replace('images', 'labels').replace('.jpg', '.txt')
                        print(f"拷贝{label_file}到目标文件夹")
                        if os.path.isfile(label_file):
                            shutil.copy(label_file, os.path.join(train_labels_path, label_file.split('\\')[-1]))
                    elif random() < train_ratio + val_ratio:
                        shutil.copy(file_path, os.path.join(val_images_path, file))
                        # 拷贝标签文件
                        label_file = file_path.replace('images', 'labels').replace('.jpg', '.txt')
                        print(f"拷贝{label_file}到目标文件夹")
                        if os.path.isfile(label_file):
                            shutil.copy(label_file, os.path.join(val_labels_path, label_file.split('\\')[-1]))
                    else:
                        shutil.copy(file_path, os.path.join(test_images_path, file))
                        # 拷贝标签文件
                        label_file = file_path.replace('images', 'labels').replace('.jpg', '.txt')
                        print(f"拷贝{label_file}到目标文件夹")
                        if os.path.isfile(label_file):
                            shutil.copy(label_file, os.path.join(test_labels_path, label_file.split('\\')[-1]))

# 统计训练集、验证集、测试集图片数量
# 并统计每个样本的类别数量
def count_dataset(target_path):
    """
    统计训练集、验证集、测试集图片数量
    :param target_path: 数据集路径
    :return: None
    """
    train_path = os.path.join(target_path, 'train')
    val_path = os.path.join(target_path, 'val')
    test_path = os.path.join(target_path, 'test')
    print(f"训练集图片数量: {len(os.listdir(os.path.join(train_path, 'images')))}")
    print(f"验证集图片数量: {len(os.listdir(os.path.join(val_path, 'images')))}")
    print(f"测试集图片数量: {len(os.listdir(os.path.join(test_path, 'images')))}")

if __name__ == '__main__':
    source_path = r'F:\project\AIProject\object-detection\03-yolo框架_口罩佩戴\data'
    target_path = r'F:\project\AIProject\object-detection\03-yolo框架_口罩佩戴\train_predict\datasets'

    #1. 划分数据集
    split_dataset(source_path, target_path, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1)

    #2. 统计数据集图片数量
    count_dataset(target_path)

                    
