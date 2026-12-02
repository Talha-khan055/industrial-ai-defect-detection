from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Main directories
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Dataset configuration
DATASET_NAME = "MVTec AD"
IMAGE_SIZE = 256

# Reproducibility
RANDOM_SEED = 42