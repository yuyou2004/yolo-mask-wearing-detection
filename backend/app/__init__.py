# app/__init__.py
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from app.config.settings import settings
from app.api.detect import router as detect_router

# 创建FastAPI实例
app = FastAPI(title="YOLO人脸/口罩检测API", version="1.0")

# 挂载静态文件
app.mount("/static", StaticFiles(directory=settings.BASE_DIR), name="static")

# 注册路由
app.include_router(detect_router)
