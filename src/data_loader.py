from pathlib import Path

from src.config import DATA_DIR


def get_dataset_path() -> Path:
    """
    Return the path to the MVTec AD dataset.
    """
    return DATA_DIR


def check_dataset_exists() -> bool:
    """
    Check whether the dataset directory exists.
    """
    return get_dataset_path().exists()