import os
import urllib.request


DATASET_URL = "https://www.gutenberg.org/files/100/100-0.txt"
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
DATASET_PATH = os.path.join(DATA_DIR, "shakespeare.txt")


def download_dataset():
    os.makedirs(DATA_DIR, exist_ok=True)

    if os.path.exists(DATASET_PATH):
        print(f"Dataset already exists at {DATASET_PATH}")
        return DATASET_PATH

    print(f"Downloading Shakespeare dataset from Project Gutenberg...")
    try:
        urllib.request.urlretrieve(DATASET_URL, DATASET_PATH)
        print(f"Dataset saved to {DATASET_PATH}")
    except Exception as e:
        print(f"Primary download failed: {e}")
        print("Falling back to TensorFlow dataset...")
        import tensorflow as tf
        path = tf.keras.utils.get_file(
            "shakespeare.txt",
            "https://storage.googleapis.com/download.tensorflow.org/data/shakespeare.txt"
        )
        with open(path, "r", encoding="utf-8") as src:
            text = src.read()
        with open(DATASET_PATH, "w", encoding="utf-8") as dst:
            dst.write(text)
        print(f"Dataset saved to {DATASET_PATH}")

    return DATASET_PATH


if __name__ == "__main__":
    download_dataset()
