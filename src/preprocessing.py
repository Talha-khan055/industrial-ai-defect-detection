import cv2

from src.config import IMAGE_SIZE


def load_image(image_path):
    """
    Load an image from disk.
    """
    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(f"Unable to load image: {image_path}")

    return image


def resize_image(image, size=IMAGE_SIZE):
    """
    Resize an image to the configured square dimensions.
    """
    return cv2.resize(image, (size, size))


def preprocess_image(image_path):
    """
    Load and resize an image.
    """
    image = load_image(image_path)
    image = resize_image(image)

    return image