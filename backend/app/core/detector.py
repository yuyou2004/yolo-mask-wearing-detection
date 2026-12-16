# app/core/detector.py
import os
from ultralytics import YOLO
from app.config.settings import settings
from app.utils.file_utils import get_static_url

class YoloDetector:
    """YOLO检测核心类"""
    def __init__(self):
        """初始化模型"""
        self._check_model()
        self.model = YOLO(settings.MODEL_PATH)

    def _check_model(self):
        """校验模型文件是否存在"""
        if not os.path.exists(settings.MODEL_PATH):
            raise FileNotFoundError(f"模型文件不存在: {settings.MODEL_PATH}")

    def detect(self, image_path: str, imgsz: int, conf: float, iou: float) -> dict:
        """
        执行图片检测
        :param image_path: 图片本地路径
        :param imgsz: 推理尺寸
        :param conf: 置信度阈值
        :param iou: IOU阈值
        :return: 格式化的检测结果
        """
        # 执行检测
        results = self.model.predict(
            source=image_path,
            save=True,
            imgsz=imgsz,
            device='cuda:0',
            project=settings.DETECT_DIR,
            name="single",
            exist_ok=True,
            iou=iou,
            conf=conf,
            verbose=False
        )
        result = results[0]

        # 格式化检测框
        boxes = []
        for box in result.boxes:
            boxes.append({
                "class_id": box.cls.int().item(),
                "class_name": result.names[box.cls.int().item()],
                "confidence": round(box.conf.item(), 4),
                "bbox": [round(x, 2) for x in box.xyxy.tolist()[0]],
                "bbox_format": "xyxy"
            })

        # 构造结果
        detect_img_path = os.path.join(result.save_dir, os.path.basename(image_path))
        return {
            "image_id": os.path.basename(image_path).split(".")[0],
            "image_origin_url": get_static_url(image_path),
            "image_detect_url": get_static_url(detect_img_path) if os.path.exists(detect_img_path) else None,
            "total_objects": len(boxes),
            "class_names": result.names,
            "boxes": boxes
        }

# 全局检测实例（避免重复加载模型）
detector = YoloDetector()
