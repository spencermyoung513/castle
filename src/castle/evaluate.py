from argparse import ArgumentParser
from pathlib import Path

import wandb
import yaml
from dotenv import load_dotenv

from castle.datamodule import EmbeddingDataModule
from castle.metrics import EvaluationMetrics
from castle.models.registry import load_model


def evaluate_checkpoint(
    ckpt: Path, datamodule: EmbeddingDataModule, device: str, *, use_wandb: bool = False
) -> EvaluationMetrics:
    model = load_model(ckpt, device=device)
    metrics = model.evaluate(datamodule, split="test")
    print(metrics)
    path = ckpt.with_suffix(".test.yaml")
    path.write_text(yaml.safe_dump(metrics.model_dump(), sort_keys=False))
    print(f"Saved test metrics to {path}")
    reference = ckpt.with_suffix(".wandb")
    if use_wandb and reference.is_file():
        load_dotenv()
        run = wandb.Api().run(reference.read_text().strip())
        run.summary["test_acc"] = metrics.accuracy
        run.summary["test_ce"] = metrics.ce_loss
        run.summary.update()
    elif use_wandb:
        print(f"No online W&B run recorded for {ckpt}. Skipping W&B update.")
    return metrics


def main() -> None:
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

    datamodule = EmbeddingDataModule(
        root_dir=args.dataset_dir,
        batch_size=args.batch_size,
        device=args.device,
        in_memory=args.in_memory,
    )
    evaluate_checkpoint(args.ckpt, datamodule, args.device, use_wandb=args.wandb)


if __name__ == "__main__":
    main()
