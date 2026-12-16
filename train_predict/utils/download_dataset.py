from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# 先设置环境变量！
os.environ["KAGGLEHUB_CACHE"] = str(DATA_DIR / "kagglehub_cache")

# 再导入 kagglehub
import kagglehub
path = kagglehub.dataset_download("andrewmvd/face-mask-detection")
print("Path to dataset files:", path)
