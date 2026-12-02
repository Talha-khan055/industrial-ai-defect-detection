from src.dataset_stats import (
    get_category_stats,
    get_all_categories,
    get_dataset_summary,
)


def test_get_category_stats():
    stats = get_category_stats("bottle")

    assert stats["category"] == "bottle"
    assert stats["train_images"] == 209
    assert stats["test_images"] == 83
    assert stats["defect_masks"] == 63


def test_get_all_categories():
    categories = get_all_categories()

    assert len(categories) == 15
    assert "bottle" in categories
    assert "cable" in categories


def test_get_dataset_summary():
    summary = get_dataset_summary()

    assert summary["total_categories"] == 15
    assert summary["total_train_images"] == 3629
    assert summary["total_test_images"] == 1725
    assert summary["total_defect_masks"] == 1258