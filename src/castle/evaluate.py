from argparse import ArgumentParser
from pathlib import Path

import torch
import wandb
import yaml
from dotenv import load_dotenv
from torch.nn import functional as F

from castle.datamodule import EmbeddingDataModule
from castle.metrics import TestMetrics, fit_temperature
from castle.models.registry import load_model


@torch.inference_mode()
def evaluate_checkpoint(
    ckpt: Path, datamodule: EmbeddingDataModule, device: str, *, use_wandb: bool = False
) -> TestMetrics:
    model = load_model(ckpt, device=device)
    datamodule.setup(stage="validate")
    val_logits, val_labels = [], []
    for X, y in datamodule.val_dataloader():
        val_logits.append(model.predict_class_logits(X))
        val_labels.append(y)
    temperature = fit_temperature(torch.cat(val_logits), torch.cat(val_labels))

    datamodule.setup(stage="test")
    correct = total = 0
    raw_loss = calibrated_loss = 0.0
    for X, y in datamodule.test_dataloader():
        logits = model.predict_class_logits(X)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += len(y)
        raw_loss += F.cross_entropy(logits, y, reduction="sum").item()
        calibrated_loss += F.cross_entropy(
            logits / temperature, y, reduction="sum"
        ).item()
    metrics = TestMetrics(
        accuracy=correct / total,
        concept_alignment=model.concept_alignment,
        ce_loss=calibrated_loss / total,
        uncalibrated_ce_loss=raw_loss / total,
        temperature=temperature,
    )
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
        run.summary["test_ce_uncalibrated"] = metrics.uncalibrated_ce_loss
        run.summary["temperature"] = metrics.temperature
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
