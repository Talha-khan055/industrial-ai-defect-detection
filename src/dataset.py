
import cv2
import torch
from torch.utils.data import Dataset

from src.config import DATA_DIR, IMAGE_SIZE


class MVTecDataset(Dataset):
    """
    PyTorch Dataset for loading MVTec AD images,
    image-level labels, and pixel-level defect masks.
    """

    def __init__(self, category, split="train"):
        self.category = category
        self.split = split

        self.category_path = DATA_DIR / category
        self.image_paths = []

        if not self.category_path.exists():
            raise FileNotFoundError(
                f"Category not found: {self.category_path}"
            )

        if split == "train":
            image_dir = self.category_path / "train" / "good"

            self.image_paths = sorted(
                image_dir.glob("*.png")
            )

        elif split == "test":
            test_dir = self.category_path / "test"

            for defect_type in sorted(test_dir.iterdir()):
                if defect_type.is_dir():
                    self.image_paths.extend(
                        sorted(defect_type.glob("*.png"))
                    )

        else:
            raise ValueError(
                "split must be either 'train' or 'test'"
            )

        if not self.image_paths:
            raise FileNotFoundError(
                f"No images found for category '{category}' "
                f"and split '{split}'"
            )

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image_path = self.image_paths[index]

        # Load image
        image = cv2.imread(str(image_path))

        if image is None:
            raise FileNotFoundError(
                f"Unable to load image: {image_path}"
            )

        # Convert BGR to RGB
        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        # Resize image
        image = cv2.resize(
            image,
            (IMAGE_SIZE, IMAGE_SIZE)
        )

        # Normalize image to [0, 1]
        image = image.astype("float32") / 255.0

        # Convert image to PyTorch tensor (C, H, W)
        image = torch.from_numpy(image).permute(2, 0, 1)

        # Assign image-level label
        label = (
            0 if image_path.parent.name == "good" else 1
        )

        # Load ground-truth defect mask
        if label == 1:
            defect_type = image_path.parent.name

            mask_path = (
                self.category_path
                / "ground_truth"
                / defect_type
                / f"{image_path.stem}_mask.png"
            )

            mask = cv2.imread(
                str(mask_path),
                cv2.IMREAD_GRAYSCALE
            )

            if mask is None:
                raise FileNotFoundError(
                    f"Unable to load mask: {mask_path}"
                )

            mask = cv2.resize(
                mask,
                (IMAGE_SIZE, IMAGE_SIZE),
                interpolation=cv2.INTER_NEAREST
            )

            mask = (mask > 0).astype("float32")

            mask = torch.from_numpy(mask)

        else:
            mask = torch.zeros(
                (IMAGE_SIZE, IMAGE_SIZE),
                dtype=torch.float32
            )

        return (
            image,
            torch.tensor(label, dtype=torch.long),
            mask
        )
