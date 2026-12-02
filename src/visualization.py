import matplotlib.pyplot as plt
import cv2


def display_image(image, title="Image"):
    """
    Display an image using Matplotlib.
    """
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(6, 6))
    plt.imshow(image)
    plt.title(title)
    plt.axis("off")
    plt.show()


def plot_confusion_matrix(matrix, class_names=None):
    """
    Plot a confusion matrix.
    """
    if class_names is None:
        class_names = ["Good", "Defective"]

    plt.figure(figsize=(6, 5))
    plt.imshow(matrix, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.colorbar()

    positions = range(len(class_names))
    plt.xticks(positions, class_names)
    plt.yticks(positions, class_names)

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            plt.text(
                col,
                row,
                str(matrix[row, col]),
                ha="center",
                va="center",
            )

    plt.tight_layout()
    plt.show()
    