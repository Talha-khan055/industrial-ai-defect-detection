from pathlib import Path

from src.config import DATA_DIR


def get_category_stats(category):
    """
    Calculate basic image statistics for one MVTec AD category.
    """
    category_path = DATA_DIR / category

    train_path = category_path / "train" / "good"
    test_path = category_path / "test"
    ground_truth_path = category_path / "ground_truth"

    train_images = list(train_path.glob("*"))
    test_images = list(test_path.rglob("*"))

    test_images = [
        image for image in test_images if image.is_file()
    ]

    defect_masks = list(ground_truth_path.rglob("*"))

    defect_masks = [
        mask for mask in defect_masks if mask.is_file()
    ]

    return {
        "category": category,
        "train_images": len(train_images),
        "test_images": len(test_images),
        "defect_masks": len(defect_masks),
    }


def get_all_categories():
    """
    Return all available MVTec AD categories.
    """
    return sorted(
        path.name
        for path in DATA_DIR.iterdir()
        if path.is_dir()
    )

def get_dataset_summary():
    """
    Calculate overall MVTec AD dataset statistics.
    """
    categories = get_all_categories()

    statistics = [
        get_category_stats(category)
        for category in categories
    ]

    return {
        "total_categories": len(categories),
        "total_train_images": sum(
            item["train_images"] for item in statistics
        ),
        "total_test_images": sum(
            item["test_images"] for item in statistics
        ),
        "total_defect_masks": sum(
            item["defect_masks"] for item in statistics
        ),
    }