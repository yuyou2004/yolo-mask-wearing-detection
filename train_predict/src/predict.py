from ultralytics import YOLO
import os

if __name__ == '__main__':
    #1. 加载训练好的模型
    model_dir = r'/root/autodl-tmp/yolo_face_mask/runs/train/yolov8l/weights/best.pt'
    model = YOLO(model=model_dir)

    #2. 预测图片
    save_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs", "predict")
    source_list = [
        r"/root/autodl-tmp/yolo_face_mask/src/test.jpeg",           # 9个目标
        r"/root/autodl-tmp/yolo_face_mask/src/test03.jpeg",         # 4个目标
    ]
    
    results = model.predict(
        source= source_list,                # 【预测源】预测图片路径列表
        save=True,                          # 【保存结果】是否保存预测结果图片    
        imgsz = 640,        
        device = 'cuda:0',          
        project = save_dir,                 # 【保存根目录】推理结果保存的根路径，所有结果文件会存放在该目录下
        name = 'face',                      # 【结果子目录】在project目录下创建的子目录名称，用于区分不同任务的结果
        exist_ok = True,                    # 【目录覆盖】如果project/name目录已存在，是否覆盖/复用该目录
        iou = 0.6,                          # 【IOU阈值】非极大值抑制（NMS）的IOU（交并比）阈值，用于过滤重复检测框    
        conf = 0.3                          # 【置信度阈值】检测框的置信度过滤阈值，只保留置信度≥0.3的检测结果
    )

    #3. 打印预测结果
    for i, result in enumerate(results):
        print(f"======================{i+1}张图片预测结果====================================>")
        print(f"总类别数量: {len(result.names)}")
        print(f"预测图片中存在的物体类别: {result.names}")
        print(f"预测图片中存在的物体数量: {len(result.boxes)}")
        print(f"预测图片中存在的物体类别索引: {result.boxes.cls}")
        print(f"预测图片中存在的物体坐标: {result.boxes.xyxy}")
        print(f"预测图片中存在的物体置信度: {result.boxes.conf}")
        print(result.boxes.cls.int().tolist())
        for j, box in enumerate(result.boxes):
            print(f"第{j+1}个物体: {result.names[box.cls.int().tolist()[0]]} 坐标: {box.xyxy} 置信度: {box.conf.item() * 100:.2f}%")
