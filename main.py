import argparse
from download_dataset import download_dataset
from preprocess import prepare_data
from train import train_model
from generate import run_generation


def main():
    parser = argparse.ArgumentParser(description="LSTM Text Generator - Shakespeare")

    parser.add_argument("--download", action="store_true",
                        help="Download the Shakespeare dataset")
    parser.add_argument("--preprocess", action="store_true",
                        help="Preprocess the dataset")
    parser.add_argument("--train", action="store_true",
                        help="Train the LSTM model")
    parser.add_argument("--generate", action="store_true",
                        help="Generate text using trained model")
    parser.add_argument("--experiment", action="store_true",
                        help="Run architecture experiments (bonus)")
    parser.add_argument("--all", action="store_true",
                        help="Run full pipeline: download, preprocess, train, generate")

    parser.add_argument("--epochs", type=int, default=50,
                        help="Number of training epochs (default: 50)")
    parser.add_argument("--batch-size", type=int, default=128,
                        help="Training batch size (default: 128)")
    parser.add_argument("--seq-length", type=int, default=100,
                        help="Sequence length (default: 100)")

    args = parser.parse_args()

    if not any([args.download, args.preprocess, args.train,
                args.generate, args.experiment, args.all]):
        args.all = True

    if args.all or args.download:
        print("\n" + "="*60)
        print("STEP 1: DOWNLOADING DATASET")
        print("="*60)
        download_dataset()

    if args.all or args.preprocess:
        print("\n" + "="*60)
        print("STEP 2: PREPROCESSING DATA")
        print("="*60)
        prepare_data(seq_length=args.seq_length)

    if args.all or args.train:
        print("\n" + "="*60)
        print("STEP 3: TRAINING MODEL")
        print("="*60)
        train_model(epochs=args.epochs, batch_size=args.batch_size,
                    seq_length=args.seq_length)

    if args.all or args.generate:
        print("\n" + "="*60)
        print("STEP 4: GENERATING TEXT")
        print("="*60)
        run_generation(seq_length=args.seq_length)

    if args.experiment:
        print("\n" + "="*60)
        print("RUNNING ARCHITECTURE EXPERIMENTS")
        print("="*60)
        from experiment import run_all_experiments
        run_all_experiments(epochs=args.epochs)

    print("\nDone!")


if __name__ == "__main__":
    main()
