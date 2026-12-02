import numpy as np

from src.evaluation import calculate_metrics


def test_calculate_metrics():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 1, 1]

    results = calculate_metrics(y_true, y_pred)

    assert results["accuracy"] == 0.75
    assert np.isclose(results["precision"], 2 / 3)
    assert results["recall"] == 1.0
    assert results["f1_score"] == 0.8


def test_confusion_matrix():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 1, 1]

    results = calculate_metrics(y_true, y_pred)

    expected = np.array([
        [1, 1],
        [0, 2]
    ])

    np.testing.assert_array_equal(
        results["confusion_matrix"],
        expected
    )