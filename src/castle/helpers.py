import random
import numpy as np
import torch
from pathlib import Path
from lightning.pytorch.callbacks import ModelCheckpoint


def fix_random_seed(random_seed: int | None):
    if random_seed is not None:
        random.seed(random_seed)
        np.random.seed(random_seed)
        torch.manual_seed(random_seed)


def load_concept_texts(path: Path) -> list[str]:
    """Load concept strings from a text file (one per line; `#` comments / blanks skipped)."""
    texts: list[str] = []
    with Path(path).open() as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            texts.append(line)
    if not texts:
        raise ValueError(f"No concepts found in {path}")
    return texts


def get_ckpt_callbacks(ckpt_dir: Path) -> list[ModelCheckpoint]:
    return [
        ModelCheckpoint(
            dirpath=ckpt_dir,
            monitor="val/total-loss",
            filename="best_val_loss",
            save_top_k=1,
            save_last=True,
            enable_version_counter=False,
        )
    ]
