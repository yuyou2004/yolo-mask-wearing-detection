"""
YOLO人脸/口罩检测接口（单张图片版）
极简版：仅支持单张图片上传检测，逻辑清晰，易上手
"""
import os
import uuid
import shutil
import threading
import time
from dataclasses import dataclass, field

import uvicorn
from fastapi import FastAPI, HTTPException, UploadFile, File, Query
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO

# ====================== 1. 基础配置（极简版） ======================
@dataclass
class Config:
    """极简配置类"""
    # 模型路径
    MODEL_PATH: str = os.getenv("YOLO_MASK_MODEL", r'/root/autodl-tmp/yolo_face_mask/runs/train/yolov8l/weights/best.pt')
    # 服务器配置
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    # 目录配置
    BASE_DIR: str = os.path.dirname(os.path.abspath(__file__))
    UPLOAD_DIR: str = field(init=False)
    DETECT_DIR: str = field(init=False)
    # 检测默认参数
    IMGSZ: int = 640
    CONF: float = 0.3
    IOU: float = 0.6
    # 支持的图片格式
    ALLOWED_EXT: list = field(default_factory=lambda: [".jpg", ".jpeg", ".png", ".webp"])

    def __post_init__(self):
        self.UPLOAD_DIR = os.path.join(self.BASE_DIR, "temp_upload")
        self.DETECT_DIR = os.path.join(self.BASE_DIR, "detect_result")

# 初始化配置
cfg = Config()
# 创建必要目录
os.makedirs(cfg.UPLOAD_DIR, exist_ok=True)
os.makedirs(cfg.DETECT_DIR, exist_ok=True)

# ====================== 2. 初始化核心组件 ======================
# FastAPI应用
app = FastAPI(title="YOLO单张图片检测接口", version="1.0")
# 挂载静态文件（前端访问图片）
app.mount("/static", StaticFiles(directory=cfg.BASE_DIR), name="static")
# 加载YOLO模型（全局唯一）
if not os.path.exists(cfg.MODEL_PATH):
    raise FileNotFoundError(f"模型文件不存在：{cfg.MODEL_PATH}")
model = YOLO(cfg.MODEL_PATH)

# ====================== 3. 简易工具函数 ======================
def gen_unique_name(filename: str) -> str:
    """生成唯一文件名"""
    ext = os.path.splitext(filename)[-1].lower()
    return f"{str(uuid.uuid4())[:8]}{ext}"

def get_img_url(file_path: str) -> str:
    """转换本地路径为前端可访问的URL"""
    rel_path = os.path.relpath(file_path, cfg.BASE_DIR)
    return f"http://{cfg.HOST}:{cfg.PORT}/static/{rel_path}".replace("\\", "/")

def clean_temp_file(file_path: str, delay: int = 3600):
    """1小时后清理临时文件"""
    def _clean():
        time.sleep(delay)
        if os.path.exists(file_path):
            os.remove(file_path)
    threading.Thread(target=_clean, daemon=True).start()

# ====================== 4. 核心接口：单张图片检测 ======================
@app.post("/detect/single", summary="单张图片人脸/口罩检测")
async def detect_single_image(
    file: UploadFile = File(..., description="上传的单张图片（jpg/png/webp）"),
    imgsz: int = Query(cfg.IMGSZ, ge=32, le=1280, description="推理图片尺寸"),
    conf: float = Query(cfg.CONF, ge=0.0, le=1.0, description="置信度阈值"),
    iou: float = Query(cfg.IOU, ge=0.0, le=1.0, description="NMS的IOU阈值")
):
    """
    单张图片检测核心接口
    - 接收前端上传的单张图片，返回检测结果（坐标/类别/置信度）
    - 返回字段：原图URL + 检测框信息 + 类别映射
    """
    try:
        # 1. 校验文件格式
        file_ext = os.path.splitext(file.filename)[-1].lower()
        if file_ext not in cfg.ALLOWED_EXT:
            raise HTTPException(status_code=400, detail=f"不支持的格式：{file_ext}，仅支持{cfg.ALLOWED_EXT}")
            
        # 2. 保存上传的图片
        unique_name = gen_unique_name(file.filename)
        upload_path = os.path.join(cfg.UPLOAD_DIR, unique_name)
        with open(upload_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        await file.close()

        # 3. 执行YOLO检测
        results = model.predict(
            source=upload_path,
            save=True,
            imgsz=imgsz,
            device='cuda:0',
            project=cfg.DETECT_DIR,
            name="single",
            exist_ok=True,
            iou=iou,
            conf=conf,
            verbose=False
        )
        result = results[0]

        # 4. 格式化检测结果
        boxes = []
        for box in result.boxes:
            boxes.append({
                "class_id": box.cls.int().item(),
                "class_name": result.names[box.cls.int().item()],
                "confidence": round(box.conf.item(), 4),
                "bbox": [round(x, 2) for x in box.xyxy.tolist()[0]],  # xyxy坐标
                "bbox_format": "xyxy"
            })

        # 5. 构造返回数据
        detect_img_path = os.path.join(result.save_dir, unique_name)
        response = {
            "image_id": unique_name.split(".")[0],
            "image_origin_url": get_img_url(upload_path),
            "image_detect_url": get_img_url(detect_img_path) if os.path.exists(detect_img_path) else None,
            "total_objects": len(boxes),
            "class_names": result.names,
            "boxes": boxes
        }

        # 6. 异步清理临时文件
        clean_temp_file(upload_path)
        if os.path.exists(detect_img_path):
            clean_temp_file(detect_img_path)

        return JSONResponse(content=response, status_code=200)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"检测失败：{str(e)}")

# ====================== 5. 辅助接口：访问图片 ======================
@app.get("/static/{file_path:path}", summary="获取图片")
async def get_image(file_path: str):
    full_path = os.path.join(cfg.BASE_DIR, file_path)
    if not os.path.exists(full_path):
        raise HTTPException(status_code=404, detail="图片不存在")
    return FileResponse(full_path)

# ====================== 6. 启动服务 ======================
if __name__ == '__main__':
    uvicorn.run(app, host=cfg.HOST, port=cfg.PORT)
    