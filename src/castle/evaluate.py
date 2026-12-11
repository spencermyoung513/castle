from argparse import ArgumentParser
from pathlib import Path

from castle.datamodule import EmbeddingDataModule
from castle.models.registry import load_model


def main():
    parser = ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--in-memory", action="store_true", help="Preload embeddings into RAM."
    )
    args = parser.parse_args()

    model = load_model(args.ckpt, device=args.device)
    datamodule = EmbeddingDataModule(
        root_dir=args.dataset_dir,
        batch_size=args.batch_size,
        device=args.device,
        in_memory=args.in_memory,
    )
    print(model.evaluate(datamodule, split="test"))


if __name__ == "__main__":
    main()
