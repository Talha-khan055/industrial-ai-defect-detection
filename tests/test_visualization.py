import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.visualization import display_image, plot_confusion_matrix


def test_display_image(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: None)

    image = np.zeros((100, 100, 3), dtype=np.uint8)

    display_image(image, title="Test Image")

    assert plt.gcf().axes[0].get_title() == "Test Image"


def test_plot_confusion_matrix(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: None)

    matrix = np.array([
        [10, 2],
        [3, 15]
    ])

    plot_confusion_matrix(matrix)

    assert plt.gcf().axes[0].get_title() == "Confusion Matrix"
    assert len(plt.gcf().axes[0].texts) == 4


def teardown_function():
    plt.close("all")