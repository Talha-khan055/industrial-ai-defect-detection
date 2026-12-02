import numpy as np
import pytest

from src.preprocessing import load_image, resize_image, preprocess_image


def test_resize_image():
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    resized = resize_image(image)

    assert resized.shape == (256, 256, 3)


def test_load_image_invalid_path():
    with pytest.raises(FileNotFoundError):
        load_image("nonexistent_image.jpg")


def test_preprocess_image_invalid_path():
    with pytest.raises(FileNotFoundError):
        preprocess_image("nonexistent_image.jpg")