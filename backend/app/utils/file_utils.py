# app/utils/file_utils.py
import os
import uuid
import threading
import time
from app.config.settings import settings

def generate_unique_filename(filename: str) -> str:
    """生成唯一文件名"""
    ext = os.path.splitext(filename)[-1].lower()
    unique_id = str(uuid.uuid4())[:8]
    return f"{unique_id}{ext}"

def get_static_url(file_path: str) -> str:
    """转换本地路径为前端可访问的URL"""
    rel_path = os.path.relpath(file_path, settings.BASE_DIR)
    return f"http://{settings.HOST}:{settings.PORT}/static/{rel_path}".replace("\\", "/")

def clean_temp_file(file_path: str, delay: int = settings.TEMP_CLEAN_DELAY):
    """异步清理临时文件"""
    def _clean():
        time.sleep(delay)
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
            except Exception as e:
                print(f"清理文件失败 {file_path}: {e}")
    threading.Thread(target=_clean, daemon=True).start()
    