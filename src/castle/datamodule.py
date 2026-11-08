from __future__ import annotations

import random
from pathlib import Path
from typing import Literal, Sequence

import h5py
import lightning as L
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import CIFAR10, CIFAR100
from tqdm import tqdm

from castle.encoder import VLMEncoder

# Faster mirrors than the default Toronto torchvision host.
_CIFAR10_URL = (
    "https://huggingface.co/datasets/MIT-OL-AI-D/cifar-10-python/"
    "resolve/c6e562aecc3a2dd5ee13f9d91630d81219c6a126/cifar-10-python.tar.gz"
)
_CIFAR100_URL = (
    "https://huggingface.co/datasets/nakroy/cifar100-python/"
    "resolve/201a32345d2c6b970e1a36c582930c83e09c96d2/cifar-100-python.tar.gz"
)

ENCODE_BATCH_SIZE = 64
DatasetName = Literal["cifar10", "cifar100"]


class EmbeddingDataset(Dataset):
    """Index into an HDF5 file of embeddings without loading it into memory."""

    def __init__(
        self,
        hdf5_path: Path,
        indices: Sequence[int] | None = None,
    ):
        self.hdf5_path = Path(hdf5_path)
        self._file: h5py.File | None = None
        with h5py.File(self.hdf5_path, "r") as f:
            n = int(f["embeddings"].shape[0])
        self.indices = list(range(n)) if indices is None else list(indices)

    def _get_file(self) -> h5py.File:
        # Re-open per process so DataLoader workers each have their own handle.
        if self._file is None:
            self._file = h5py.File(self.hdf5_path, "r")
        return self._file

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.indices[idx]
        f = self._get_file()
        x = torch.from_numpy(np.asarray(f["embeddings"][row], dtype=np.float32))
        y = torch.tensor(int(f["labels"][row]), dtype=torch.long)
        return x, y

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_file"] = None
        return state


def _encoder_slug(encoder_name: str) -> str:
    return encoder_name.replace("/", "_")


def _load_cifar(name: DatasetName, data_dir: Path, train: bool) -> CIFAR10 | CIFAR100:
    if name == "cifar10":
        CIFAR10.url = _CIFAR10_URL
        return CIFAR10(root=str(data_dir), train=train, download=True)
    CIFAR100.url = _CIFAR100_URL
    return CIFAR100(root=str(data_dir), train=train, download=True)


def _infer_num_classes(dataset: CIFAR10 | CIFAR100, labels: np.ndarray) -> int:
    if hasattr(dataset, "classes") and dataset.classes is not None:
        return len(dataset.classes)
    return int(labels.max()) + 1


def _write_embedding_hdf5(
    hdf5_path: Path,
    dataset: CIFAR10 | CIFAR100,
    encoder: VLMEncoder,
    encoder_name: str,
    dataset_name: str,
) -> tuple[int, int]:
    """Encode images into a new HDF5 cache. Returns (embed_dim, num_classes)."""
    n = len(dataset)
    labels = np.asarray(dataset.targets, dtype=np.int64)
    num_classes = _infer_num_classes(dataset, labels)

    # Probe embed dim from a single forward without holding all embeddings.
    probe = encoder.encode_images([dataset[0][0]])
    embed_dim = int(probe.shape[-1])

    hdf5_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = hdf5_path.with_suffix(hdf5_path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    with h5py.File(tmp_path, "w") as f:
        emb_ds = f.create_dataset(
            "embeddings",
            shape=(n, embed_dim),
            dtype=np.float32,
            chunks=(min(ENCODE_BATCH_SIZE, n), embed_dim),
        )
        lab_ds = f.create_dataset(
            "labels",
            shape=(n,),
            dtype=np.int64,
            chunks=(min(ENCODE_BATCH_SIZE, n),),
        )
        f.attrs["encoder"] = encoder_name
        f.attrs["dataset"] = dataset_name
        f.attrs["embed_dim"] = embed_dim
        f.attrs["num_classes"] = num_classes

        for start in tqdm(
            range(0, n, ENCODE_BATCH_SIZE),
            desc=f"Encoding {dataset_name} -> {hdf5_path.name}",
        ):
            end = min(start + ENCODE_BATCH_SIZE, n)
            images = [dataset[i][0] for i in range(start, end)]
            embeddings = encoder.encode_images(images).detach().cpu().numpy()
            emb_ds[start:end] = embeddings.astype(np.float32, copy=False)
            lab_ds[start:end] = labels[start:end]

    tmp_path.replace(hdf5_path)
    return embed_dim, num_classes


def _read_hdf5_attrs(hdf5_path: Path) -> tuple[int, int]:
    with h5py.File(hdf5_path, "r") as f:
        return int(f.attrs["embed_dim"]), int(f.attrs["num_classes"])


def _read_labels(hdf5_path: Path) -> np.ndarray:
    with h5py.File(hdf5_path, "r") as f:
        return np.asarray(f["labels"][:], dtype=np.int64)


def _read_indexed_rows(
    hdf5_path: Path, indices: Sequence[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Load embedding and label rows. Indices may be unsorted."""
    index = np.asarray(indices, dtype=np.int64)
    order = np.argsort(index, kind="stable")
    with h5py.File(hdf5_path, "r") as handle:
        embeddings = np.asarray(handle["embeddings"][index[order]], dtype=np.float32)
        labels = np.asarray(handle["labels"][index[order]], dtype=np.int64)
    inverse = np.empty_like(order)
    inverse[order] = np.arange(order.shape[0])
    return embeddings[inverse], labels[inverse]


def _seed_worker(_worker_id: int) -> None:
    """Seed worker RNGs from the DataLoader generator."""
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def _dataloader(
    dataset: Dataset,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
) -> DataLoader:
    """Build a DataLoader whose shuffle and workers are fixed by ``seed``."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        generator=generator,
        worker_init_fn=_seed_worker,
    )


def _k_shot_indices(
    indices: np.ndarray, labels: np.ndarray, k: int, seed: int
) -> np.ndarray:
    """Draw exactly k train indices per class, without replacement."""
    rng = np.random.default_rng(seed)
    chosen = []
    for label in np.unique(labels[indices]):
        pool = indices[labels[indices] == label]
        if len(pool) < k:
            raise ValueError(
                f"class {int(label)} has {len(pool)} train examples, need {k}"
            )
        chosen.append(rng.choice(pool, size=k, replace=False))
    return np.concatenate(chosen)


class EmbeddingDataModule(L.LightningDataModule):
    """Lightning DataModule over cached VLM embeddings for classification."""

    def __init__(
        self,
        encoder_name: str,
        batch_size: int = 64,
        device: str = "cpu",
        data_dir: Path = Path("data/cifar10"),
        cache_dir: Path = Path("cache"),
        val_ratio: float = 0.1,
        num_workers: int = 0,
        seed: int = 0,
        k_shots: int | None = None,
    ):
        super().__init__()
        self.data_dir = Path(data_dir)
        name = self.data_dir.name
        if name == "cifar10" or name == "cifar100":
            self.dataset_name: DatasetName = name
        else:
            raise ValueError(
                f"data_dir name must be 'cifar10' or 'cifar100', got {name!r}"
            )
        self.encoder_name = encoder_name
        self.batch_size = batch_size
        self.device = device
        self.cache_dir = Path(cache_dir)
        self.val_ratio = val_ratio
        self.num_workers = num_workers
        self.seed = seed
        self.k_shots = k_shots

        self.embed_dim: int | None = None
        self.num_classes: int | None = None
        self._train_ds: EmbeddingDataset | None = None
        self._val_ds: EmbeddingDataset | None = None
        self._test_ds: EmbeddingDataset | None = None

    @property
    def cache_root(self) -> Path:
        return self.cache_dir / _encoder_slug(self.encoder_name) / self.dataset_name

    def setup(self, stage: str | None = None) -> None:
        train_path = self.cache_root / "train.hdf5"
        test_path = self.cache_root / "test.hdf5"

        if not (train_path.exists() and test_path.exists()):
            encoder = VLMEncoder(self.encoder_name, device=self.device)
            for split_name, train_flag, path in (
                ("train", True, train_path),
                ("test", False, test_path),
            ):
                if path.exists():
                    continue
                raw = _load_cifar(self.dataset_name, self.data_dir, train=train_flag)
                _write_embedding_hdf5(
                    path,
                    raw,
                    encoder,
                    self.encoder_name,
                    self.dataset_name,
                )
            del encoder

        self.embed_dim, self.num_classes = _read_hdf5_attrs(train_path)
        labels = _read_labels(train_path)
        indices = np.arange(len(labels))
        train_idx, val_idx = train_test_split(
            indices,
            test_size=self.val_ratio,
            random_state=self.seed,
            stratify=labels,
        )
        if self.k_shots is not None:
            train_idx = _k_shot_indices(train_idx, labels, self.k_shots, self.seed)

        if stage in (None, "fit"):
            self._train_ds = EmbeddingDataset(train_path, indices=train_idx.tolist())
            self._val_ds = EmbeddingDataset(train_path, indices=val_idx.tolist())
        if stage in (None, "test", "predict"):
            self._test_ds = EmbeddingDataset(test_path)

    def load_split(
        self, split: Literal["train", "val", "test"]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Materialize one split as ``(embeddings, labels)``."""
        dataset = {
            "train": self._train_ds,
            "val": self._val_ds,
            "test": self._test_ds,
        }[split]
        if dataset is None:
            raise RuntimeError(f"{split} split is not set up")
        return _read_indexed_rows(dataset.hdf5_path, dataset.indices)

    def train_dataloader(self) -> DataLoader:
        assert self._train_ds is not None
        return _dataloader(
            self._train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            seed=self.seed,
        )

    def val_dataloader(self) -> DataLoader:
        assert self._val_ds is not None
        return _dataloader(
            self._val_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            seed=self.seed,
        )

    def test_dataloader(self) -> DataLoader:
        assert self._test_ds is not None
        return _dataloader(
            self._test_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            seed=self.seed,
        )
