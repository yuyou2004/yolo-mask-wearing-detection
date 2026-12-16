# app/config/settings.py
from dataclasses import dataclass, field
import os

@dataclass
class Settings:
    """全局配置类"""
    # 模型配置
    MODEL_PATH: str = os.getenv("YOLO_MASK_MODEL", r'/root/autodl-tmp/yolo_face_mask/runs/train/yolov8l/weights/best.pt')
    # 服务器配置
    HOST: str = "0.0.0.0"
    PORT: int = 6006
    # 目录配置（基于项目根目录）
    BASE_DIR: str = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    UPLOAD_DIR: str = field(init=False)
    DETECT_DIR: str = field(init=False)
    # 检测参数
    DEFAULT_IMGSZ: int = 640
    DEFAULT_CONF: float = 0.3
    DEFAULT_IOU: float = 0.6
    # 图片格式
    ALLOWED_EXT: list = field(default_factory=lambda: [".jpg", ".jpeg", ".png", ".webp"])
    # 临时文件清理
    TEMP_CLEAN_DELAY: int = 3600

    def __post_init__(self):
        """初始化动态目录"""
        self.UPLOAD_DIR = os.path.join(self.BASE_DIR, "temp_upload")
        self.DETECT_DIR = os.path.join(self.BASE_DIR, "detect_result")
        # 创建目录（确保存在）
        os.makedirs(self.UPLOAD_DIR, exist_ok=True)
        os.makedirs(self.DETECT_DIR, exist_ok=True)

# 全局配置实例
settings = Settings()
