from src.config import (
    PROJECT_ROOT,
    DATA_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    DATASET_NAME,
    IMAGE_SIZE,
)


def main():
    print("=" * 50)
    print("INDUSTRIAL AI - DEFECT DETECTION")
    print("=" * 50)

    print(f"Project root : {PROJECT_ROOT}")
    print(f"Dataset      : {DATASET_NAME}")
    print(f"Image size   : {IMAGE_SIZE} x {IMAGE_SIZE}")

    print("\nProject directories:")
    print(f"Data         : {DATA_DIR}")
    print(f"Models       : {MODELS_DIR}")
    print(f"Reports      : {REPORTS_DIR}")

    print("\nApplication initialized successfully!")


if __name__ == "__main__":
    main()