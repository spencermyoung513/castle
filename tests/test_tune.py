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
from castle.metrics import EvaluationMetrics, fit_temperature
from castle.results import read_tuning_results
from castle.training import train
from castle.tuning.grid import boundaries, extensions
from castle.tuning.search import _summarize, tune


class TuneTests(TestCase):
    def test_temperature(self) -> None:
        logits = torch.tensor([[0.0, 0.5]], dtype=torch.float64).repeat(4, 1)
        labels = torch.tensor([1, 1, 1, 0])
        temperature = fit_temperature(logits, labels)
        self.assertAlmostEqual((logits / temperature).softmax(1)[0, 1].item(), 0.75)
        self.assertEqual(fit_temperature(torch.zeros_like(logits), labels), 1.0)

    def test_read_tuning_results(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            results = pl.DataFrame({"concept_alignment": [0.5, 1.0]})
            results.write_csv(path)
            self.assertTrue(read_tuning_results(path).equals(results))

    def test_boundaries(self) -> None:
        space = {"a": [3, 1, 2], "b": [2, 1], "c": [1], "d": [1, 2, 3]}
        self.assertEqual(
            boundaries(space, {"a": 1, "b": 2, "c": 1, "d": 2}),
            ["a=1 (lower bound)", "b=2 (upper bound)"],
        )

    def test_extensions(self) -> None:
        space = {
            "alpha": [0.01, 0.1],
            "l2_penalty": [1, 2],
            "l1_ratio": [0.5, 0.99],
            "gamma": [1, 2, 4],
            "lmbda": [0.001],
        }
        winner = dict(alpha=0.1, l2_penalty=1, l1_ratio=0.99, gamma=2, lmbda=0.001)
        factors = {"alpha": 5, "l2_penalty": 4, "gamma": 2, "lmbda": 10}
        self.assertEqual(
            extensions(space, winner, factors), {"alpha": 0.5, "l2_penalty": 0.25}
        )

    def test_expansion_resume(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ("train", "val", "test"):
                (root / f"{split}.hdf5").touch()
            path = Path("configs/cifar-100/class-name-concepts/tune/creg.yaml")
            settings = yaml.safe_load(path.read_text())
            settings.update(runs_dir=root, expand_rounds=2, num_trials=2)
            for invalid in [1, 0, -2, float("inf"), float("nan")]:
                with self.assertRaises(ValueError):
                    TuneConfig(**settings, expansion_factors={"gamma": invalid})
            custom = TuneConfig(**settings, expansion_factors={"gamma": 3})
            self.assertEqual(custom.expansion_factors, {"gamma": 3, "lmbda": 10})
            settings["dataset"]["root_dir"] = root
            settings["method"]["search_space"] = {"gamma": [2, 1], "lmbda": [0.1, 1]}
            config = TuneConfig(**settings)
            output = config.get_run_dir("tune")
            metrics = EvaluationMetrics(accuracy=0.8, ce_loss=1, concept_alignment=0.5)
            with (
                patch("castle.tuning.search.prepare_experiment"),
                patch(
                    "castle.tuning.search.fit_trial", return_value=(metrics, 1)
                ) as fit,
                patch("castle.tuning.search.train") as train_winner,
            ):
                tune(config)
                self.assertEqual(fit.call_count, 18)
                train_winner.assert_called_once()
                history = yaml.safe_load((output / "expansion.yaml").read_text())
                self.assertEqual(history[0]["added"], {"gamma": 4, "lmbda": 0.01})
                self.assertEqual(history[1]["stop"], "no expandable boundary")
                results = output / "results.csv"
                original = read_tuning_results(results)
                original.head(15).write_csv(results)
                fit.reset_mock()
                tune(config, resume=True)
                self.assertEqual(fit.call_count, 3)
                changed = TuneConfig(**settings, expansion_factors={"gamma": 3})
                with self.assertRaisesRegex(ValueError, "different tuning config"):
                    tune(changed, resume=True)
                self.assertTrue(original.equals(read_tuning_results(results)))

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
        self.assertEqual(_summarize(results, 1)["candidate"].to_list(), [1, 3, 5, 2, 4])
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
                output = method / "tune/baseline"
                with (
                    patch(
                        "castle.training._encode_concepts",
                        return_value=torch.eye(4)[:2],
                    ) as encode,
                    patch("castle.training._tracking_run", return_value=nullcontext()),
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
                        self.assertIn("uncalibrated_ce_loss", metrics)
                        self.assertGreater(metrics["temperature"], 0)
                    last = method / "train/baseline-best/trial-5/metrics.yaml"
                    last.unlink()
                    with patch("castle.training.fit_trial") as fit:
                        tune(config, resume=True)
                        fit.assert_called_once()
                        self.assertEqual(fit.call_args.args[2], 4)
                    trial = method / "train/baseline-best" / "trial-1"
                    self.assertTrue((trial / "metrics.yaml").exists())
                    self.assertTrue((trial / "model.ckpt").exists())
