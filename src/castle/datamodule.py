from pathlib import Path

import h5py
import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def _dataloader(
    dataset: Dataset,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
    )


def _sample_indices(
    labels: np.ndarray, num_classes: int, shots: int, seed: int
) -> np.ndarray:
    if shots < 1:
        raise ValueError("shots must be positive")

    rng = np.random.default_rng(seed)
    indices: list[np.ndarray] = []
    for label in range(num_classes):
        rows = np.flatnonzero(labels == label)
        if len(rows) < shots:
            raise ValueError(f"Class {label} has {len(rows)} examples, need {shots}")
        rng.shuffle(rows)
        indices.append(rows[:shots])

    # HDF5 requires increasing indices for fancy indexing.
    return np.sort(np.concatenate(indices))


class EmbeddingDataset(Dataset):
    def __init__(
        self,
        path: Path,
        *,
        in_memory: bool = False,
        shots: int | None = None,
        seed: int = 0,
    ):
        self._indices: np.ndarray | None = None
        self.path = Path(path)
        self._file: h5py.File | None = None
        self._data: tuple[torch.Tensor, torch.Tensor] | None = None
        with h5py.File(self.path, "r") as f:
            self.num_embeddings = int(f["embeddings"].shape[0])
            self.embed_dim = int(f["embeddings"].shape[1])
            self.num_classes = int(f.attrs["num_classes"])
            rows: slice | np.ndarray = slice(None)
            if shots is None and "source_rows" in f:
                raise ValueError("This embedding cache only supports few-shot training")
            if shots is not None:
                # Sample in the original split before mapping into a partial cache.
                if "source_rows" in f:
                    selected = _sample_indices(
                        f["source_labels"][:], self.num_classes, shots, seed
                    )
                    cached = f["source_rows"][:]
                    rows = np.searchsorted(cached, selected)
                    if np.any(rows >= len(cached)) or not np.array_equal(
                        cached[rows], selected
                    ):
                        raise ValueError(
                            f"Missing embeddings for {shots} shots, seed {seed}"
                        )
                else:
                    rows = _sample_indices(
                        f["labels"][:], self.num_classes, shots, seed
                    )
                self.num_embeddings = len(rows)
                self._indices = rows
            if in_memory:
                self._data = (
                    torch.from_numpy(f["embeddings"].astype(np.float32)[rows]),
                    torch.from_numpy(f["labels"].astype(np.int64)[rows]),
                )

    def _get_file(self) -> h5py.File:
        if self._file is None:
            self._file = h5py.File(self.path, "r")
        return self._file

    def __len__(self) -> int:
        return self.num_embeddings

    def __getitem__(self, idx: int | slice) -> tuple[torch.Tensor, torch.Tensor]:
        if self._data is not None:
            embeddings, labels = self._data
            return embeddings[idx], labels[idx]
        if self._indices is not None:
            idx = self._indices[idx]
        f = self._get_file()
        x = torch.from_numpy(np.asarray(f["embeddings"][idx], dtype=np.float32))
        y = torch.from_numpy(np.asarray(f["labels"][idx], dtype=np.int64))
        return x, y

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_file"] = None
        return state


class EmbeddingDataModule(L.LightningDataModule):
    def __init__(
        self,
        root_dir: Path,
        batch_size: int = 64,
        device: str = "cpu",
        seed: int = 0,
        *,
        in_memory: bool = False,
        shots: int | None = None,
    ):
        super().__init__()
        self.root_dir = Path(root_dir)
        self.batch_size = batch_size
        self.device = device
        self.seed = seed
        self.in_memory = in_memory
        self.shots = shots

        self.embed_dim: int | None = None
        self.num_classes: int | None = None
        self._train_ds: EmbeddingDataset | None = None
        self._val_ds: EmbeddingDataset | None = None
        self._test_ds: EmbeddingDataset | None = None

    def setup(self, stage: str | None = None) -> None:
        train_path = self.root_dir / "train.hdf5"
        val_path = self.root_dir / "val.hdf5"
        test_path = self.root_dir / "test.hdf5"

        if not (train_path.exists() and val_path.exists() and test_path.exists()):
            raise FileNotFoundError(
                f"One or more required embedding files are missing in {self.root_dir}"
            )

        if stage in (None, "fit"):
            if self._train_ds is None:
                self._train_ds = EmbeddingDataset(
                    train_path,
                    in_memory=self.in_memory,
                    shots=self.shots,
                    seed=self.seed,
                )
            self.embed_dim = self._train_ds.embed_dim
            self.num_classes = self._train_ds.num_classes
        if stage in (None, "fit", "validate"):
            if self._val_ds is None:
                self._val_ds = EmbeddingDataset(val_path, in_memory=self.in_memory)
            if stage == "validate":
                self.embed_dim = self._val_ds.embed_dim
                self.num_classes = self._val_ds.num_classes
        if stage in (None, "test", "predict"):
            if self._test_ds is None:
                self._test_ds = EmbeddingDataset(test_path, in_memory=self.in_memory)
            if stage is not None:
                self.embed_dim = self._test_ds.embed_dim
                self.num_classes = self._test_ds.num_classes

    def train_dataloader(self) -> DataLoader:
        assert self._train_ds is not None
        return _dataloader(
            self._train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            seed=self.seed,
        )

    def val_dataloader(self) -> DataLoader:
        assert self._val_ds is not None
        return _dataloader(
            self._val_ds,
            batch_size=self.batch_size,
            shuffle=False,
            seed=self.seed,
        )

    def test_dataloader(self) -> DataLoader:
        assert self._test_ds is not None
        return _dataloader(
            self._test_ds,
            batch_size=self.batch_size,
            shuffle=False,
            seed=self.seed,
        )
