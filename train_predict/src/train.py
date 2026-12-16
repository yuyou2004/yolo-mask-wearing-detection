from ultralytics import YOLO
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent                # 项目根目录
print(PROJECT_ROOT)                                                         
MODEL_PATH = PROJECT_ROOT / "train_predict" / "yolov8l.pt"                # 模型路径 yolov8n.pt, yolov8s.pt, yolov8m.pt, yolov8l.pt, yolov8x.pt
# MODEL_PATH = PROJECT_ROOT / "train_predict" / "runs" / "train" / "yolov8l_version02" / "weights" / "last.pt"          # 模型路径 yolov8n.pt, yolov8s.pt, yolov8m.pt, yolov8l.pt, yolov8x.pt
TRAIN_PATH = PROJECT_ROOT / "train_predict" / "runs" / "train"              # 训练输出路径
SOURCE_PATH = PROJECT_ROOT / "archive" / "yolo_dataset" / "face_mask.yaml"    # 数据集路径（682训练/171验证，yaml内为相对路径）

"""
✅ YOLOv8 detect 官方标准（优先用这个，教案推荐）
- n：nano，微型｜**3.2M 参数**｜适合 ESP32-S3、RK3566、低算力边缘
- s：small，小型｜**11.2M 参数**｜平衡速度精度，工业项目首选
- m：medium，中型｜**25.9M 参数**｜精度更高，显存要求上升
- l：large，大型｜**43.7M 参数**｜适合有显卡的服务器训练
- x：extra large，超大型｜**68.2M 参数**｜追求最高精度，显存消耗巨大
"""

if __name__ == '__main__':
    #1. 加载预训练模型
    model = YOLO(MODEL_PATH, task='detect')

    #2. 训练模型
    model.train(
        data=SOURCE_PATH,                   # 训练数据集yaml文件路径
        imgsz=640,                          # 输入图像尺寸
        batch=16,                           # 批处理大小。version03 图片多，16 会在 16GB 显存上撑满
        epochs=100,                         # 训练轮数
        project=TRAIN_PATH,                 # 保存输出路径
        name='yolov8l_version03',           # 保存文件名
        exist_ok=True,                      # 存在同名模型时是否覆盖
        save=True,                          # 保存模型权重
        device = '0',                       # 指定使用的GPU设备
        patience = 10,                    # 耐心值 10, 连续 10 轮的验证集 mAP 都 没有提升;
        cache=False,                        # 一万多张图不要整批缓存在内存里，否则容易把显存分配挤失败
        # resume=True,                      # 用预训练权重新开训练；续训时改为 True，且 model 指向未完成的 last.pt
        amp = False,                       # 禁用 AMP，避免校验下载

        # ========== 新增：解决样本不均衡的核心参数 ==========
        augment=True,                       # 开启YOLOv8内置数据增强（旋转、翻转、缩放等）
        hsv_h=0.015,                        # 色调增强幅度（增大增强，默认0.015）
        hsv_s=0.7,                          # 饱和度增强幅度（默认0.7）
        hsv_v=0.4,                          # 明度增强幅度（默认0.4）
        degrees=10.0,                       # 旋转角度范围（±10°，增大可增强）
        translate=0.1,                      # 平移范围（±10%，默认0.1）
        scale=0.5,                          # 缩放范围（0.5-1.5倍，默认0.5）
        fliplr=0.5,                         # 水平翻转概率（默认0.5）
        mosaic=1.0,                         # Mosaic增强概率（默认1.0，提升小样本鲁棒性）
        mixup=0.1,                          # Mixup增强概率（0.1，混合样本，适合小样本）
    )

    