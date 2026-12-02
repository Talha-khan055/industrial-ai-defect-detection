
import torch

from src.model import DefectClassifier


def test_model_output_shape():
    model = DefectClassifier()
    images = torch.randn(4, 3, 256, 256)

    outputs = model(images)

    assert outputs.shape == (4, 2)


def test_model_output_is_finite():
    model = DefectClassifier()
    images = torch.randn(2, 3, 256, 256)

    outputs = model(images)

    assert torch.isfinite(outputs).all()


def test_model_parameters_require_grad():
    model = DefectClassifier()

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    assert len(trainable_parameters) > 0
