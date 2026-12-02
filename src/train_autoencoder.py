
import torch
import torch.nn as nn
import torch.optim as optim

from src.data_module import create_dataloader
from src.model import ConvAutoencoder


def train_autoencoder(
    category="bottle",
    epochs=5,
    batch_size=8,
    learning_rate=0.001,
):
    """Train an autoencoder using only normal MVTec images."""

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Training device: {device}")

    train_loader = create_dataloader(
        category=category,
        split="train",
        batch_size=batch_size,
    )

    model = ConvAutoencoder().to(device)

    criterion = nn.MSELoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for images, labels, masks in train_loader:
            images = images.to(device)

            optimizer.zero_grad()

            reconstructed = model(images)

            loss = criterion(reconstructed, images)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        epoch_loss = running_loss / len(train_loader)

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Reconstruction Loss: {epoch_loss:.6f}"
        )

    print("Autoencoder training completed!")

    return model


if __name__ == "__main__":
    train_autoencoder()
