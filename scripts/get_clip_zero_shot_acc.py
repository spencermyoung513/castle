"""Zero-shot top-1 accuracy of a VLM on one split of CIFAR-10 or CIFAR-100.

Each image is scored by cosine similarity against class-name prompts of the
form "a photo of a {class}." Underscores in CIFAR-100 names become spaces.
val is the stratified 10% holdout of the official train set used by
EmbeddingDataModule (seed 0). train and test are the official sets.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from castle.datamodule import ENCODE_BATCH_SIZE, DatasetName, _load_cifar
from castle.encoder import SUPPORTED_ENCODERS, VLMEncoder

# Same holdout as EmbeddingDataModule defaults.
VAL_RATIO = 0.1
VAL_SEED = 0
PROMPT_TEMPLATE = "a photo of a {name}."


def _default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _class_prompts(class_names: list[str]) -> list[str]:
    return [PROMPT_TEMPLATE.format(name=name.replace("_", " ")) for name in class_names]


def _split_indices(targets: np.ndarray, split: str) -> np.ndarray:
    indices = np.arange(len(targets))
    if split != "val":
        return indices
    _, val_idx = train_test_split(
        indices,
        test_size=VAL_RATIO,
        random_state=VAL_SEED,
        stratify=targets,
    )
    return val_idx


def zero_shot_accuracy(
    encoder: VLMEncoder,
    dataset_name: DatasetName,
    split: str,
    data_dir: Path,
    batch_size: int,
) -> tuple[float, int, int]:
    raw = _load_cifar(dataset_name, data_dir, train=split != "test")
    class_names = list(raw.classes)
    text_embeddings = encoder.encode_texts(_class_prompts(class_names))

    targets = np.asarray(raw.targets, dtype=np.int64)
    indices = _split_indices(targets, split)

    correct = 0
    for start in tqdm(
        range(0, len(indices), batch_size),
        desc=f"{dataset_name} {split}",
    ):
        batch = indices[start : start + batch_size]
        images = [raw[int(i)][0] for i in batch]
        labels = torch.as_tensor(targets[batch], device=text_embeddings.device)
        image_embeddings = encoder.encode_images(images)
        preds = (image_embeddings @ text_embeddings.T).argmax(dim=-1)
        correct += int((preds == labels).sum())

    total = len(indices)
    return correct / total, correct, total


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--encoder",
        required=True,
        choices=sorted(SUPPORTED_ENCODERS),
        help="VLM to evaluate, e.g. openai/clip-rn50",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["cifar10", "cifar100"],
    )
    parser.add_argument(
        "--split",
        required=True,
        choices=["train", "val", "test"],
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Defaults to cuda, then mps, then cpu",
    )
    parser.add_argument("--batch-size", type=int, default=ENCODE_BATCH_SIZE)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Defaults to data/<dataset>",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = args.device or _default_device()
    data_dir = args.data_dir or Path("data") / args.dataset
    encoder = VLMEncoder(args.encoder, device=device)
    accuracy, correct, total = zero_shot_accuracy(
        encoder,
        args.dataset,
        args.split,
        data_dir,
        args.batch_size,
    )
    print(
        f"{args.encoder}  {args.dataset}  {args.split}  "
        f"top-1 {accuracy:.4f}  ({correct}/{total})"
    )


if __name__ == "__main__":
    main()
