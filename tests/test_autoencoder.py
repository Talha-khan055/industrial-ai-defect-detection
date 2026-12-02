
import torch

from src.model import ConvAutoencoder


def test_autoencoder_output_shape():
    model = ConvAutoencoder()
    images = torch.rand(2, 3, 256, 256)

    reconstructed = model(images)

    assert reconstructed.shape == images.shape


def test_autoencoder_output_range():
    model = ConvAutoencoder()
    images = torch.rand(2, 3, 256, 256)

    reconstructed = model(images)

    assert torch.all(reconstructed >= 0)
    assert torch.all(reconstructed <= 1)


def test_autoencoder_backward_pass():
    model = ConvAutoencoder()
    images = torch.rand(2, 3, 256, 256)

    reconstructed = model(images)
    loss = torch.nn.functional.mse_loss(
        reconstructed, images
    )

    loss.backward()

    assert loss.item() > 0
    assert model.encoder[0].weight.grad is not None
