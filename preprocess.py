import os
import json
import string
import numpy as np


DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
DATASET_PATH = os.path.join(DATA_DIR, "shakespeare.txt")
MAPPINGS_PATH = os.path.join(DATA_DIR, "char_mappings.json")

SEQ_LENGTH = 100
STEP_SIZE = 3
VALIDATION_SPLIT = 0.1


def load_and_clean_text(filepath=DATASET_PATH):
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    text = text.lower()

    allowed_chars = set(string.ascii_lowercase + string.digits + " \n")
    text = "".join(ch if ch in allowed_chars else " " for ch in text)

    while "  " in text:
        text = text.replace("  ", " ")

    text = text.strip()
    return text


def create_char_mappings(text):
    chars = sorted(set(text))
    char_to_idx = {ch: i for i, ch in enumerate(chars)}
    idx_to_char = {i: ch for i, ch in enumerate(chars)}
    return chars, char_to_idx, idx_to_char


def save_mappings(char_to_idx, idx_to_char, filepath=MAPPINGS_PATH):
    data = {
        "char_to_idx": char_to_idx,
        "idx_to_char": {str(k): v for k, v in idx_to_char.items()}
    }
    with open(filepath, "w") as f:
        json.dump(data, f)


def load_mappings(filepath=MAPPINGS_PATH):
    with open(filepath, "r") as f:
        data = json.load(f)
    char_to_idx = data["char_to_idx"]
    idx_to_char = {int(k): v for k, v in data["idx_to_char"].items()}
    return char_to_idx, idx_to_char


def create_sequences(text, char_to_idx, seq_length=SEQ_LENGTH, step_size=STEP_SIZE):
    sequences = []
    targets = []

    for i in range(0, len(text) - seq_length, step_size):
        seq = text[i:i + seq_length]
        target = text[i + seq_length]
        sequences.append([char_to_idx[ch] for ch in seq])
        targets.append(char_to_idx[target])

    X = np.array(sequences, dtype=np.int32)
    y = np.array(targets, dtype=np.int32)

    return X, y


def prepare_data(seq_length=SEQ_LENGTH, step_size=STEP_SIZE, val_split=VALIDATION_SPLIT):
    print("Loading and cleaning text...")
    text = load_and_clean_text()
    print(f"Text length: {len(text):,} characters")

    chars, char_to_idx, idx_to_char = create_char_mappings(text)
    vocab_size = len(chars)
    print(f"Vocabulary size: {vocab_size} unique characters")

    save_mappings(char_to_idx, idx_to_char)
    print(f"Character mappings saved to {MAPPINGS_PATH}")

    print(f"Creating sequences (length={seq_length}, step={step_size})...")
    X, y = create_sequences(text, char_to_idx, seq_length, step_size)
    print(f"Total sequences: {len(X):,}")

    split_idx = int(len(X) * (1 - val_split))
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]

    print(f"Training sequences: {len(X_train):,}")
    print(f"Validation sequences: {len(X_val):,}")

    return X_train, y_train, X_val, y_val, vocab_size, char_to_idx, idx_to_char


if __name__ == "__main__":
    X_train, y_train, X_val, y_val, vocab_size, _, _ = prepare_data()
    print(f"\nPreprocessing complete!")
    print(f"X_train shape: {X_train.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"X_val shape: {X_val.shape}")
    print(f"y_val shape: {y_val.shape}")
