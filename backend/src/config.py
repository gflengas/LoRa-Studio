import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv(Path(__file__).resolve().parents[2] / '.env')

# Configuration settings
COMFYUI_URL = os.getenv("COMFYUI_URL", "http://127.0.0.1:8188").rstrip("/")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = Path(os.getenv("MODELS_DIR", PROJECT_ROOT / "models"))
INFERENCE_OUTPUT = PROJECT_ROOT / "outputs" / "inference"
COMFYUI_OUTPUT = Path(os.getenv("COMFYUI_OUTPUT", PROJECT_ROOT / "outputs" / "comfyui"))
TRAINING_DIR = PROJECT_ROOT / ".runtime" / "training"
TRAINING_OUTPUT = PROJECT_ROOT / "outputs" / "training"
TRAINING_IMAGE = os.getenv("TRAINING_IMAGE", "lora-studio-training:local")
FLUX_DEV_MODEL = os.getenv("FLUX_DEV_MODEL", "camenduru/FLUX.1-dev-diffusers")
LLAMACPP_URL = os.getenv("LLAMACPP_URL", "http://127.0.0.1:8080").rstrip("/")
CAPTION_MODEL = os.getenv("CAPTION_MODEL", "qwen4-35b")
CAPTIONING_DIR = PROJECT_ROOT / ".runtime" / "captioning"
GPU_DIR = PROJECT_ROOT / ".runtime" / "gpu"
