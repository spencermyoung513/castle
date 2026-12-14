from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import h5py
import numpy as np
import torch

from castle.configs import TrainConfig
from castle.datamodule import EmbeddingDataModule, EmbeddingDataset


class LowShotTests(TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        for split in ("train", "val", "test"):
            with h5py.File(self.root / f"{split}.hdf5", "w") as f:
                f.attrs["num_classes"] = 3
                f["embeddings"] = np.arange(60, dtype=np.float32)[:, None]
                f["labels"] = np.arange(60) % 3

    def test_nested_samples(self) -> None:
        previous: set[int] = set()
        for shots in (1, 2, 4, 8, 16):
            data = EmbeddingDataModule(self.root, shots=shots, seed=42)
            data.setup()
            train = data.train_dataloader().dataset
            self.assertEqual(len(train), shots * 3)
            self.assertEqual(len(data.val_dataloader().dataset), 60)
            self.assertEqual(len(data.test_dataloader().dataset), 60)
            x, y = train[:]
            self.assertEqual(torch.bincount(y).tolist(), [shots] * 3)
            self.assertTrue(torch.equal(x.flatten().long() % 3, y))
            rows = set(x.flatten().long().tolist())
            self.assertLess(previous, rows)
            previous = rows

            cached = EmbeddingDataset(train.path, shots=shots, seed=42, in_memory=True)
            self.assertTrue(torch.equal(cached[:][0], x))
            self.assertTrue(torch.equal(cached[0][0], train[0][0]))
            other = EmbeddingDataset(train.path, shots=shots, seed=43)
            self.assertFalse(torch.equal(other[:][0], x))

    def test_insufficient_samples(self) -> None:
        with self.assertRaisesRegex(ValueError, "Class 0 has 20"):
            EmbeddingDataModule(self.root, shots=21).setup("fit")

    def test_run_paths(self) -> None:
        config = TrainConfig.model_validate(
            dict(
                run_name="baseline",
                dataset=dict(name="cifar-100", root_dir=self.root, shots=4),
                encoder="google/siglip2-base-patch16-224",
                method=dict(name="linear", hparams={}),
            )
        )
        for stage in ("train", "tune"):
            self.assertEqual(
                config.get_run_dir(stage),
                Path(f"runs/cifar-100-4shot/none/linear/{stage}/baseline"),
            )
