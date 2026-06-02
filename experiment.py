import os
import numpy as np
import tensorflow as tf
from preprocess import load_and_clean_text, create_char_mappings, create_sequences
from model import build_model, build_deep_model


MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


def run_experiment(model_builder, model_name, X_train, y_train, X_val, y_val,
                   vocab_size, seq_length, epochs=10, batch_size=128):
    print(f"\n{'='*60}")
    print(f"Experiment: {model_name}")
    print(f"{'='*60}")

    model = model_builder(vocab_size, seq_length)
    model.summary()

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=3,
                restore_best_weights=True,
                verbose=1
            )
        ],
        verbose=1
    )

    best_val_loss = min(history.history["val_loss"])
    best_val_acc = max(history.history["val_accuracy"])
    total_params = model.count_params()

    save_path = os.path.join(MODELS_DIR, f"{model_name.replace(' ', '_').lower()}.keras")
    model.save(save_path)

    return {
        "name": model_name,
        "best_val_loss": best_val_loss,
        "best_val_acc": best_val_acc,
        "total_params": total_params,
        "epochs_trained": len(history.history["loss"]),
        "save_path": save_path
    }


def run_all_experiments(epochs=10):
    os.makedirs(MODELS_DIR, exist_ok=True)

    text = load_and_clean_text()
    chars, char_to_idx, idx_to_char = create_char_mappings(text)
    vocab_size = len(chars)

    results = []

    print("\n" + "="*60)
    print("EXPERIMENT 1: Single LSTM (256 units), seq_length=100")
    print("="*60)
    X, y = create_sequences(text, char_to_idx, seq_length=100, step_size=3)
    split = int(len(X) * 0.9)
    result = run_experiment(
        lambda vs, sl: build_model(vs, sl, lstm_units=256),
        "Single LSTM 256",
        X[:split], y[:split], X[split:], y[split:],
        vocab_size, 100, epochs=epochs
    )
    results.append(result)

    tf.keras.backend.clear_session()

    print("\n" + "="*60)
    print("EXPERIMENT 2: Deep LSTM (2x256 units), seq_length=100")
    print("="*60)
    result = run_experiment(
        lambda vs, sl: build_deep_model(vs, sl, lstm_units=256),
        "Deep LSTM 2x256",
        X[:split], y[:split], X[split:], y[split:],
        vocab_size, 100, epochs=epochs
    )
    results.append(result)

    tf.keras.backend.clear_session()

    print("\n" + "="*60)
    print("EXPERIMENT 3: Single LSTM (256 units), seq_length=50")
    print("="*60)
    X_50, y_50 = create_sequences(text, char_to_idx, seq_length=50, step_size=3)
    split_50 = int(len(X_50) * 0.9)
    result = run_experiment(
        lambda vs, sl: build_model(vs, sl, lstm_units=256),
        "Single LSTM seq50",
        X_50[:split_50], y_50[:split_50], X_50[split_50:], y_50[split_50:],
        vocab_size, 50, epochs=epochs
    )
    results.append(result)

    tf.keras.backend.clear_session()

    print("\n" + "="*60)
    print("EXPERIMENT 4: Single LSTM (256 units), seq_length=150")
    print("="*60)
    X_150, y_150 = create_sequences(text, char_to_idx, seq_length=150, step_size=3)
    split_150 = int(len(X_150) * 0.9)
    result = run_experiment(
        lambda vs, sl: build_model(vs, sl, lstm_units=256),
        "Single LSTM seq150",
        X_150[:split_150], y_150[:split_150], X_150[split_150:], y_150[split_150:],
        vocab_size, 150, epochs=epochs
    )
    results.append(result)

    print("\n\n" + "="*80)
    print("EXPERIMENT RESULTS COMPARISON")
    print("="*80)
    print(f"{'Model':<25} {'Val Loss':>10} {'Val Acc':>10} {'Params':>12} {'Epochs':>8}")
    print("-"*80)
    for r in results:
        print(f"{r['name']:<25} {r['best_val_loss']:>10.4f} {r['best_val_acc']:>10.4f} "
              f"{r['total_params']:>12,} {r['epochs_trained']:>8}")
    print("="*80)

    best = min(results, key=lambda x: x["best_val_loss"])
    print(f"\nBest performing model: {best['name']} (val_loss={best['best_val_loss']:.4f})")

    return results


if __name__ == "__main__":
    run_all_experiments(epochs=10)
