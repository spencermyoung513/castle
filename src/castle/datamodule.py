import random
from pathlib import Path
import h5py
import torch
import numpy as np
from torch.utils.data import DataLoader, Dataset
import lightning as L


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


class EmbeddingDataset(Dataset):
    def __init__(self, path: Path):
        self.path = Path(path)
        self._file: h5py.File | None = None
        with h5py.File(self.path, "r") as f:
            self.num_embeddings = int(f["embeddings"].shape[0])
            self.embed_dim = int(f["embeddings"].shape[1])

    def _get_file(self) -> h5py.File:
        # Re-open per process so DataLoader workers each have their own handle.
        if self._file is None:
            self._file = h5py.File(self.path, "r")
        return self._file

    def __len__(self) -> int:
        return self.num_embeddings

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        f = self._get_file()
        x = torch.from_numpy(np.asarray(f["embeddings"][idx], dtype=np.float32))
        y = torch.tensor(int(f["labels"][idx]), dtype=torch.long)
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
        num_workers: int = 0,
        seed: int = 0,
    ):
        super().__init__()
        self.root_dir = Path(root_dir)
        self.batch_size = batch_size
        self.device = device
        self.num_workers = num_workers
        self.seed = seed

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
            self._train_ds = EmbeddingDataset(train_path)
            self._val_ds = EmbeddingDataset(val_path)
        if stage in (None, "test", "predict"):
            self._test_ds = EmbeddingDataset(test_path)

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
