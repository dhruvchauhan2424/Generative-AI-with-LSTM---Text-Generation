import os
import tensorflow as tf
from preprocess import prepare_data, SEQ_LENGTH
from model import build_model, get_model_summary


MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.keras")


def train_model(epochs=50, batch_size=128, seq_length=SEQ_LENGTH):
    os.makedirs(MODELS_DIR, exist_ok=True)

    X_train, y_train, X_val, y_val, vocab_size, _, _ = prepare_data(seq_length=seq_length)

    print(f"\nBuilding model...")
    model = build_model(vocab_size, seq_length)
    get_model_summary(model)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=BEST_MODEL_PATH,
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1
        )
    ]

    print(f"\nStarting training...")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Sequence length: {seq_length}")
    print("-" * 50)

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks
    )

    print(f"\nTraining complete!")
    print(f"Best model saved to {BEST_MODEL_PATH}")

    final_train_loss = history.history["loss"][-1]
    final_val_loss = history.history["val_loss"][-1]
    final_train_acc = history.history["accuracy"][-1]
    final_val_acc = history.history["val_accuracy"][-1]

    print(f"\nFinal Metrics:")
    print(f"  Train Loss: {final_train_loss:.4f} | Train Accuracy: {final_train_acc:.4f}")
    print(f"  Val Loss:   {final_val_loss:.4f} | Val Accuracy:   {final_val_acc:.4f}")

    return model, history


if __name__ == "__main__":
    train_model()
