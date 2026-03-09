import os
from pathlib import Path

# Base directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Model paths
NORMALIZATION_MODEL_PATH = BASE_DIR / "models" / "normalization_model.bin"
CATEGORIZATION_MODEL_PATH = BASE_DIR / "models" / "categorization_model.bin"

# Server configuration
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))
RELOAD = os.getenv("RELOAD", "False") == "True"

# Logging configuration
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

