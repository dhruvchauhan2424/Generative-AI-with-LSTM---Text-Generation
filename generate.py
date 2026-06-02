import os
import numpy as np
import tensorflow as tf
from preprocess import load_mappings, load_and_clean_text, SEQ_LENGTH


MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.keras")
OUTPUTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
OUTPUT_FILE = os.path.join(OUTPUTS_DIR, "generated_samples.txt")


def sample_with_temperature(predictions, temperature=1.0):
    predictions = np.asarray(predictions).astype("float64")
    predictions = np.log(predictions + 1e-8) / temperature
    exp_predictions = np.exp(predictions)
    predictions = exp_predictions / np.sum(exp_predictions)
    probabilities = np.random.multinomial(1, predictions, 1)
    return np.argmax(probabilities)


def generate_text(model, seed_text, char_to_idx, idx_to_char, length=500,
                  temperature=1.0, seq_length=SEQ_LENGTH):
    text = seed_text.lower()

    valid_chars = set(char_to_idx.keys())
    text = "".join(ch if ch in valid_chars else " " for ch in text)

    if len(text) < seq_length:
        source_text = load_and_clean_text()
        text = source_text[:seq_length - len(text)] + text

    if len(text) > seq_length:
        text = text[-seq_length:]

    generated = list(text)

    for _ in range(length):
        x_input = np.array([[char_to_idx[ch] for ch in text]])
        predictions = model.predict(x_input, verbose=0)[0]
        next_idx = sample_with_temperature(predictions, temperature)
        next_char = idx_to_char[next_idx]
        generated.append(next_char)
        text = text[1:] + next_char

    return "".join(generated)


def run_generation(model_path=BEST_MODEL_PATH, seq_length=SEQ_LENGTH):
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    print("Loading model...")
    model = tf.keras.models.load_model(model_path)

    print("Loading character mappings...")
    char_to_idx, idx_to_char = load_mappings()

    seed_texts = [
        "to be or not to be",
        "shall i compare thee",
        "the quality of mercy",
        "now is the winter of",
        "all the world is a stage"
    ]

    temperatures = [0.2, 0.5, 1.0, 1.2]

    all_outputs = []

    for seed in seed_texts:
        all_outputs.append(f"{'='*80}")
        all_outputs.append(f"SEED: \"{seed}\"")
        all_outputs.append(f"{'='*80}")

        for temp in temperatures:
            print(f"\nGenerating with seed=\"{seed}\", temperature={temp}...")
            generated = generate_text(
                model, seed, char_to_idx, idx_to_char,
                length=500, temperature=temp, seq_length=seq_length
            )

            all_outputs.append(f"\n--- Temperature: {temp} ---")
            all_outputs.append(generated)
            all_outputs.append("")

        all_outputs.append("\n")

    output_text = "\n".join(all_outputs)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write(output_text)

    print(f"\nAll generated samples saved to {OUTPUT_FILE}")
    print("\n" + output_text)

    return output_text


if __name__ == "__main__":
    run_generation()
