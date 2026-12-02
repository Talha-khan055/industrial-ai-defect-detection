import pytest
import torch

from src.dataset import MVTecDataset
from src.dataset_stats import get_all_categories


@pytest.mark.parametrize("category", get_all_categories())
def test_dataset_loading(category):
    train_dataset = MVTecDataset(category, split="train")
    test_dataset = MVTecDataset(category, split="test")

    assert len(train_dataset) > 0
    assert len(test_dataset) > 0


def test_training_sample():
    dataset = MVTecDataset("bottle", split="train")

    image, label, mask = dataset[0]

    assert image.shape == (3, 256, 256)
    assert image.dtype == torch.float32
    assert label.item() == 0
    assert mask.shape == (256, 256)


def test_defective_sample():
    dataset = MVTecDataset("bottle", split="test")

    index = next(
        i for i, path in enumerate(dataset.image_paths)
        if path.parent.name != "good"
    )

    image, label, mask = dataset[index]

    assert label.item() == 1
    assert mask.shape == (256, 256)
    assert set(mask.unique().tolist()).issubset({0.0, 1.0})