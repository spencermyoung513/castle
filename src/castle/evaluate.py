from argparse import ArgumentParser
from pathlib import Path

import wandb
import yaml
from dotenv import load_dotenv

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
    parser.add_argument(
        "--wandb", action="store_true", help="Update the original online run's summary."
    )
    args = parser.parse_args()
    reference = args.ckpt.with_suffix(".wandb")
    if args.wandb and not reference.is_file():
        parser.error(f"No online W&B run recorded for {args.ckpt}.")

    model = load_model(args.ckpt, device=args.device)
    datamodule = EmbeddingDataModule(
        root_dir=args.dataset_dir,
        batch_size=args.batch_size,
        device=args.device,
        in_memory=args.in_memory,
    )
    metrics = model.evaluate(datamodule, split="test")
    print(metrics)
    path = args.ckpt.with_suffix(".test.yaml")
    path.write_text(yaml.safe_dump(metrics.model_dump(), sort_keys=False))
    print(f"Saved test metrics to {path}")
    if args.wandb:
        load_dotenv()
        run = wandb.Api().run(reference.read_text().strip())
        run.summary["test_acc"] = metrics.accuracy
        run.summary["test_ce"] = metrics.ce_loss
        run.summary.update()


if __name__ == "__main__":
    main()
