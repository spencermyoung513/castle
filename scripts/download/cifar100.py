from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from torchvision.datasets import CIFAR100
from tqdm import tqdm

_CIFAR100_URL = (
    "https://huggingface.co/datasets/nakroy/cifar100-python/"
    "resolve/201a32345d2c6b970e1a36c582930c83e09c96d2/cifar-100-python.tar.gz"
)


def main(
    output_dir: str,
    val_size: float = 0.1,
    seed: int = 1998,
):
    out_path = Path(output_dir)
    raw_dir = out_path / "_raw"

    print("Downloading CIFAR-100...")
    CIFAR100.url = _CIFAR100_URL
    train_full = CIFAR100(root=str(raw_dir), train=True, download=True)
    test_set = CIFAR100(root=str(raw_dir), train=False, download=True)
    classes: list[str] = train_full.classes

    # Split train set into train-val 90-10 by class
    indices = list(range(len(train_full)))
    train_idx, val_idx = train_test_split(
        indices,
        test_size=val_size,
        random_state=seed,
        stratify=train_full.targets,
    )

    def _save_subset(dataset: CIFAR100, subset_indices: np.ndarray, split_name: str):
        for idx in tqdm(subset_indices, desc=f"Organizing / saving {split_name}"):
            img, label_idx = dataset[idx]
            class_name = str(classes[label_idx])

            save_dir = out_path / split_name / class_name
            save_dir.mkdir(parents=True, exist_ok=True)

            img.save(save_dir / f"{split_name}_{idx:05d}.png")

    _save_subset(train_full, train_idx, "train")
    _save_subset(train_full, val_idx, "val")
    _save_subset(test_set, range(len(test_set)), "test")

    print(f"\nDone! Dataset exported to: {out_path.resolve()}")


if __name__ == "__main__":
    main(
        output_dir="data/cifar-100",
        val_size=0.1,
        seed=1998,
    )
