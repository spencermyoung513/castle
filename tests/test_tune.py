from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import h5py
import polars as pl
import torch
import yaml

from castle.configs import TrainConfig, TuneConfig
from castle.results import read_tuning_results
from castle.train import train
from castle.tune import _summarize, tune


class TuneTests(TestCase):
    def test_read_tuning_results(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            results = pl.DataFrame({"concept_alignment": [0.5, 1.0]})
            results.write_csv(path)
            self.assertTrue(read_tuning_results(path).equals(results))

    def test_ranking(self) -> None:
        results = pl.DataFrame(
            {
                "candidate": [1, 2, 3, 4, 5],
                "seed": [1] * 5,
                "val_ce": [0.5, 0.3, 0.3, float("nan"), 0.3],
                "val_acc": [1.0, 0.7, 0.8, 1.0, 0.8],
                "concept_alignment": [1.0] * 5,
                "fit_seconds": [1.0] * 5,
            }
        )
        self.assertEqual(_summarize(results, 1)["candidate"].to_list(), [3, 5, 2, 1, 4])
        self.assertFalse(_summarize(results, 2)["eligible"].any())

    def test_tuning(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            paths = list(Path("configs/cifar-10").glob("*/tune/*.yaml"))
            self.assertTrue(paths)
            for path in paths:
                settings = yaml.safe_load(path.read_text())
                settings.update(device="cpu", runs_dir=root, num_trials=2)
                settings["dataset"]["root_dir"] = root
                for split in ("train", "val", "test"):
                    with h5py.File(root / f"{split}.hdf5", "w") as handle:
                        handle.attrs["encoder"] = settings["encoder"]
                        if split != "test":
                            handle.attrs["num_classes"] = 3
                            handle["labels"] = torch.arange(12) % 3
                            handle["embeddings"] = torch.eye(4).repeat(3, 1)
                space = settings["method"]["search_space"]
                with self.assertRaises(ValueError):
                    TuneConfig(
                        **settings
                        | {
                            "method": settings["method"]
                            | {"search_space": {"invalid": [1]}}
                        }
                    )
                for idx, name in enumerate(space):
                    space[name] = space[name][: 2 if idx == 0 else 1]
                if path.stem in {"creg", "pcbm-h"}:
                    settings["method"]["hparams"]["num_epochs"] = 1
                config = TuneConfig(**settings)
                method = root / "cifar-10" / path.parents[1].name / path.stem
                output = method / "tune/initial"
                with (
                    patch(
                        "castle.train._encode_concepts", return_value=torch.eye(4)[:2]
                    ) as encode,
                    patch("castle.train._tracking_run", return_value=nullcontext()),
                ):
                    tune(config)
                    encode.assert_called_once()
                    results = pl.read_csv(output / "results.csv")
                    self.assertEqual(results["seed"].to_list(), [1998, 1999] * 2)
                    results.head(3).write_csv(output / "results.csv")
                    tune(config, resume=True)
                    self.assertEqual(pl.read_csv(output / "results.csv").height, 4)
                    self.assertFalse(list(output.rglob("*.ckpt")))
                    self.assertFalse(list(output.rglob("metrics.csv")))
                    best = TrainConfig(
                        **yaml.safe_load((output / "best.yaml").read_text())
                    )
                    self.assertEqual((best.seed, best.num_trials), (2000, 5))
                    with self.assertRaises(FileExistsError):
                        train(best)
                    self.assertFalse(list(method.rglob("model.test.yaml")))
                    with h5py.File(root / "test.hdf5", "a") as handle:
                        handle.attrs["num_classes"] = 3
                        handle["labels"] = torch.arange(12) % 3
                        handle["embeddings"] = torch.eye(4).repeat(3, 1)
                    for idx in range(1, 6):
                        trial = best.get_run_dir("train") / f"trial-{idx}"
                        (trial / "model.wandb").write_text(f"team/project/{idx}")
                    with patch("wandb.Api") as api:
                        tune(config, resume=True, evaluate_best=True)
                        run = api.return_value.run
                        self.assertEqual(run.call_count, 5 if config.use_wandb else 0)
                        if config.use_wandb:
                            summary = run.return_value.summary
                            self.assertEqual(summary.update.call_count, 5)
                    for idx in range(1, 6):
                        trial = best.get_run_dir("train") / f"trial-{idx}"
                        metrics = yaml.safe_load(
                            (trial / "model.test.yaml").read_text()
                        )
                        self.assertIn("accuracy", metrics)
                        self.assertIn("ce_loss", metrics)
                    last = method / "train/initial-best/trial-5/metrics.yaml"
                    last.unlink()
                    with patch("castle.train._fit_trial") as fit:
                        tune(config, resume=True)
                        fit.assert_called_once()
                        self.assertEqual(fit.call_args.args[2], 4)
                    trial = method / "train/initial-best" / "trial-1"
                    self.assertTrue((trial / "metrics.yaml").exists())
                    self.assertTrue((trial / "model.ckpt").exists())
