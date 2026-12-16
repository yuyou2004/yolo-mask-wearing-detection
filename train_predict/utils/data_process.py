import os
import shutil

from numpy import imag
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

class_name_to_id = {"without_mask": 0, "with_mask": 1, "mask_weared_incorrect": 2}

def xml_to_txt(xml_dir, txt_dir):
    """
    将xml文件转换为txt文件
    :param xml_dir: xml文件路径
    :param txt_dir: txt文件路径
    """
    if not os.path.exists(txt_dir):
        os.makedirs(txt_dir)

    for xml_file in os.listdir(xml_dir):
        # 1. 组装txt文件路径
        txt_file_path = os.path.join(txt_dir, xml_file.replace('.xml', '.txt'))
        xml_file_path = os.path.join(xml_dir, xml_file)
        print(f"Processing {xml_file_path}...")

        # 2. 读取xml文件内容
        with open(xml_file_path, 'r') as f:
            xml_content = f.read()

            # 3. 解析xml文件内容
            import xml.etree.ElementTree as ET
            root = ET.fromstring(xml_content)                 # 获取根节点

            # 4. 获取文件名,图片大小,类别数量
            filename = root.find('filename').text             # 获取文件名, 查找子节点, find()方法
            image_width = int(root.find('size').find('width').text)     # 获取图片宽度, find()方法
            image_height = int(root.find('size').find('height').text)   
            
            #5. 获取所有object标签
            objects = root.findall('object')                  # 获取目标对象, 使用findall()方法, 返回列表
            # 6. 遍历所有object标签,获取类别名称和坐标
            with open(txt_file_path, 'w') as f:               # 
                for obj in objects:
                    class_name = obj.find('name').text
                    class_id = class_name_to_id[class_name]
                    xmin = int(obj.find('bndbox').find('xmin').text)
                    ymin = int(obj.find('bndbox').find('ymin').text)
                    xmax = int(obj.find('bndbox').find('xmax').text)
                    ymax = int(obj.find('bndbox').find('ymax').text)
                    # 7. 转化为yolo格式,写入txt文件
                    x_center = (xmin + xmax) / (2.0 * image_width)
                    y_center = (ymin + ymax) / (2.0 * image_height)
                    width = (xmax - xmin) / image_width
                    height = (ymax - ymin) / image_height
                    f.write(f"{class_id} {x_center} {y_center} {width} {height}\n")

def split_train_val(src_dir, dst_dir, train_ratio=0.8):
    """
    将txt文件按比例分为训练集和验证集
    :param txt_dir: txt文件路径
    :param train_ratio: 训练集占比
    """
    if not os.path.exists(dst_dir):
        os.makedirs(dst_dir)

    # 1. 获取所有images文件路径
    images_dir = os.path.join(src_dir, 'images')
    labels_dir = os.path.join(src_dir, 'labels')
    images_files = [file for file in os.listdir(images_dir)]            #[xxx.png, xxx.png, xxx.png.......] -> 853
    print(f"Total {len(images_files)} images found.")
    # print(images_files)

    # 2. 按比例分割训练集和验证集
    train_images_files = images_files[:int(len(images_files) * train_ratio)]        #[xxx.png, xxx.png, xxx.png.......] -> 0.8*853
    val_images_files = images_files[int(len(images_files) * train_ratio):]          #[xxx.png, xxx.png, xxx.png.......] -> 0.2*853

    # 3. 保存训练集和验证集txt文件
    train_image_dir = os.path.join(dst_dir, 'train', 'images')              # xxx/train/images
    val_image_dir = os.path.join(dst_dir, 'val', 'images')                  # xxx/val/images
    train_label_dir = os.path.join(dst_dir, 'train', 'labels')              # xxx/train/labels
    val_label_dir = os.path.join(dst_dir, 'val', 'labels')                  # xxx/val/labels
    os.makedirs(train_image_dir, exist_ok=True)
    os.makedirs(val_image_dir, exist_ok=True)
    os.makedirs(train_label_dir, exist_ok=True)
    os.makedirs(val_label_dir, exist_ok=True)

    # 4. 遍历训练集和验证集图片,分别写入train,val文件夹
    for image_file in train_images_files:
        src_image_path = os.path.join(images_dir, image_file)               # yyy/images/xxx.png
        dst_image_path = os.path.join(train_image_dir, image_file)          # xxx/train/images/xxx.png
        shutil.copy(src_image_path, dst_image_path)

        src_label_path = os.path.join(labels_dir, image_file.replace('.png', '.txt'))
        dst_label_path = os.path.join(train_label_dir, image_file.replace('.png', '.txt'))
        shutil.copy(src_label_path, dst_label_path)

    for image_file in val_images_files:
        src_image_path = os.path.join(images_dir, image_file)
        dst_image_path = os.path.join(val_image_dir, image_file)
        shutil.copy(src_image_path, dst_image_path)

        src_label_path = os.path.join(labels_dir, image_file.replace('.png', '.txt'))
        dst_label_path = os.path.join(val_label_dir, image_file.replace('.png', '.txt'))
        shutil.copy(src_label_path, dst_label_path)

if __name__ == '__main__':
    xml_dir = PROJECT_ROOT / "data" / "data_version02"/ "annotations"
    txt_dir = PROJECT_ROOT / "data" / "data_version02" / "labels"
    xml_to_txt(xml_dir, txt_dir)

    src_dir = PROJECT_ROOT / "data" / "data_version02"
    dst_dir = PROJECT_ROOT / "train_predict" / "datasets_version02"
    split_train_val(src_dir, dst_dir, train_ratio=0.8)

    print("数据处理完成")
            


        