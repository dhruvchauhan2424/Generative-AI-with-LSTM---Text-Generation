# LSTM Text Generator — Shakespeare

A character-level text generator built with an LSTM neural network, trained on Shakespeare's complete works. Given a seed phrase, the model generates new text in a Shakespearean style.

## Dataset

**Source:** [Shakespeare's Complete Works — Project Gutenberg](https://www.gutenberg.org/files/100/100-0.txt)

The dataset is automatically downloaded when running the pipeline. A fallback to [TensorFlow's Shakespeare dataset](https://storage.googleapis.com/download.tensorflow.org/data/shakespeare.txt) is used if the primary source is unavailable.

## Project Structure

```
├── main.py               → Single entry point (runs full pipeline or individual steps)
├── download_dataset.py   → Downloads the Shakespeare text dataset
├── preprocess.py         → Text cleaning, tokenization, sequence creation
├── model.py              → LSTM model architectures (base + deep)
├── train.py              → Training loop with callbacks
├── generate.py           → Text generation with temperature sampling
├── experiment.py         → Bonus: architecture comparison experiments
├── requirements.txt      → Python dependencies
├── data/                 → Downloaded dataset + character mappings
├── models/               → Saved trained models
└── outputs/              → Generated text samples
```

## Setup

```bash
pip install -r requirements.txt
```

**Requirements:** Python 3.10+, TensorFlow 2.15+, NumPy

## Usage

### Run Full Pipeline (Download → Preprocess → Train → Generate)

```bash
python main.py
```

### Run Individual Steps

```bash
python main.py --download
python main.py --preprocess
python main.py --train --epochs 50 --batch-size 128
python main.py --generate
```

### Run Architecture Experiments (Bonus)

```bash
python main.py --experiment --epochs 10
```

### Custom Configuration

```bash
python main.py --all --epochs 30 --batch-size 64 --seq-length 150
```

## Model Architecture

### Base Model
```
Embedding (vocab_size → 256) → LSTM (256 units) → Dropout (0.2) → Dense (softmax)
```

### Deep Model (Used in Experiments)
```
Embedding (vocab_size → 256) → LSTM (256, return_sequences) → Dropout (0.2) → LSTM (256) → Dropout (0.2) → Dense (softmax)
```

- **Loss:** Sparse Categorical Crossentropy
- **Optimizer:** Adam (lr=0.001)
- **Callbacks:** EarlyStopping (patience=5), ModelCheckpoint, ReduceLROnPlateau

## Preprocessing

1. Text converted to lowercase
2. Punctuation removed (only letters, digits, spaces, newlines retained)
3. Character-level tokenization
4. Sliding window creates input sequences (length=100, step=3)
5. 90/10 train/validation split

## Text Generation

The model uses **temperature-based sampling** to control creativity:

| Temperature | Behavior |
|-------------|----------|
| 0.2 | Conservative, repetitive but coherent |
| 0.5 | Balanced creativity and coherence |
| 1.0 | Creative, diverse output |
| 1.2 | Highly creative, may be less coherent |

Five seed phrases are used for generation:
- "to be or not to be"
- "shall i compare thee"
- "the quality of mercy"
- "now is the winter of"
- "all the world is a stage"

## Bonus: Architecture Experiments

The `experiment.py` script compares four configurations:

| Experiment | Architecture | Sequence Length |
|-----------|-------------|----------------|
| 1 | Single LSTM (256) | 100 |
| 2 | Deep LSTM (2×256) | 100 |
| 3 | Single LSTM (256) | 50 |
| 4 | Single LSTM (256) | 150 |

Results are printed as a comparison table showing validation loss, accuracy, parameter count, and epochs trained.

## CLI Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--download` | Download dataset only | - |
| `--preprocess` | Preprocess data only | - |
| `--train` | Train model only | - |
| `--generate` | Generate text only | - |
| `--experiment` | Run architecture experiments | - |
| `--all` | Full pipeline (default if no flag) | - |
| `--epochs` | Training epochs | 50 |
| `--batch-size` | Batch size | 128 |
| `--seq-length` | Input sequence length | 100 |
"# Generative-AI-with-LSTM---Text-Generation" 
