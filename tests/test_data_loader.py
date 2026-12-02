from src.data_loader import get_dataset_path, check_dataset_exists


def test_get_dataset_path():
    path = get_dataset_path()

    assert path.name == "data"
    assert path.exists()


def test_check_dataset_exists():
    assert check_dataset_exists() is True