# main.py
import uvicorn
from app import app
from app.config.settings import settings

if __name__ == '__main__':
    # 启动服务
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=True  # 开发环境开启热重载，生产环境关闭
    )
