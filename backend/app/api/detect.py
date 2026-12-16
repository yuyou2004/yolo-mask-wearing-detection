# app/api/detect.py
import os
import shutil
from fastapi import APIRouter, UploadFile, File, Query, HTTPException
from fastapi.responses import JSONResponse
from app.config.settings import settings
from app.core.detector import detector
from app.utils.file_utils import generate_unique_filename, clean_temp_file

# 创建路由实例（模块化路由）
router = APIRouter(prefix="/detect", tags=["检测接口"])

@router.post("/single", summary="单张图片人脸/口罩检测")
async def detect_single(
    file: UploadFile = File(..., description="单张图片文件"),
    imgsz: int = Query(settings.DEFAULT_IMGSZ, ge=32, le=1280),
    conf: float = Query(settings.DEFAULT_CONF, ge=0.0, le=1.0),
    iou: float = Query(settings.DEFAULT_IOU, ge=0.0, le=1.0)
):
    try:
        # 1. 校验文件格式
        file_ext = os.path.splitext(file.filename)[-1].lower()
        if file_ext not in settings.ALLOWED_EXT:
            raise HTTPException(status_code=400, detail=f"不支持的格式：{file_ext}，仅支持{settings.ALLOWED_EXT}")

        # 2. 保存上传文件
        unique_name = generate_unique_filename(file.filename)
        upload_path = os.path.join(settings.UPLOAD_DIR, unique_name)
        with open(upload_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        await file.close()

        # 3. 调用核心检测逻辑
        detect_result = detector.detect(upload_path, imgsz, conf, iou)

        # 4. 清理临时文件
        clean_temp_file(upload_path)
        detect_img_path = f"{settings.DETECT_DIR}/single/{unique_name}"
        if os.path.exists(detect_img_path):
            clean_temp_file(detect_img_path)

        return JSONResponse(content=detect_result, status_code=200)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"检测失败：{str(e)}")
