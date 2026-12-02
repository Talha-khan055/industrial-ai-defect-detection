from src.config import (
    PROJECT_ROOT,
    DATA_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    IMAGE_SIZE,
    RANDOM_SEED,
)


def test_project_root_exists():
    assert PROJECT_ROOT.exists()


def test_data_directory_exists():
    assert DATA_DIR.exists()


def test_models_directory_exists():
    assert MODELS_DIR.exists()


def test_reports_directory_exists():
    assert REPORTS_DIR.exists()


def test_image_size_is_valid():
    assert IMAGE_SIZE == 256


def test_random_seed_is_valid():
    assert RANDOM_SEED == 42