from torch.utils.data import DataLoader

from src.dataset import MVTecDataset 
def create_dataloader(
    category,
    split="train",
    batch_size=16,
    num_workers=0
):
    """
    Create a PyTorch DataLoader for MVTec AD.
    """

    dataset = MVTecDataset(
        category=category,
        split=split
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        drop_last=False
    )

    return dataloader