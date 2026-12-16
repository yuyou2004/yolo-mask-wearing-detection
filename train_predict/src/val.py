from unittest import result
from ultralytics import YOLO

if __name__ == '__main__':
    #1. 加载模型
    model = YOLO("/home/jason/workdir/object-detection/yolo_face_mask/runs/train/yolov8l/weights/best.pt")

    #2. 评估模型
    validation_results = model.val(
        data="/home/jason/workdir/object-detection/yolo_face_mask/data/face-mask-detection-datasets/face_mask.yaml", 
        imgsz=640,                   # 图像大小
        batch=16,                    # 批处理大小
        conf=0.25,                   # 置信度阈值
        iou=0.6,                     # 交并比阈值
        device="0"                   # 设备
    )
    print(validation_results)
    # print(results.box.map)
    # print(results.box.map50)
    # print(results.box.map75)
    # print(results.box.maps)
    