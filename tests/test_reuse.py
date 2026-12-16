from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import yaml

from castle.configs import TuneConfig
from castle.metrics import EvaluationMetrics
from castle.results import read_tuning_results
from castle.reuse import remove_previous_winners
from castle.tune import Search, run_searches, tune


class ReuseTests(TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        for split in ("train", "val", "test"):
            (self.root / f"{split}.hdf5").touch()

    def config(self, method: str, **kwargs: object) -> TuneConfig:
        path = Path("configs/cifar-100/class-name-concepts/tune") / f"{method}.yaml"
        settings = yaml.safe_load(path.read_text())
        settings["dataset"]["root_dir"] = self.root
        return TuneConfig(**(settings | kwargs), runs_dir=self.root)

    @patch("castle.tune.train")
    @patch("castle.tune._prepare")
    @patch("castle.tune._fit_trial")
    def test_matched(self, fit, prepare, train) -> None:
        def score(*args, **kwargs) -> tuple[EvaluationMetrics, float]:
            return EvaluationMetrics(
                accuracy=fit.call_count / 100, ce_loss=1, concept_alignment=0.5
            ), 1

        fit.side_effect = score
        configs = [
            self.config(name, matched=True, expand_rounds=3)
            for name in ("creg", "pcbm-h")
        ]
        run_searches([Search(c, False, False) for c in configs], False, False)
        self.assertEqual(fit.call_count, 54)
        self.assertEqual(train.call_count, 2)
        for config in configs:
            output = config.get_run_dir("tune")
            results = read_tuning_results(output / "results.csv")
            self.assertEqual(results.height, 27)
            history = yaml.safe_load((output / "expansion.yaml").read_text())
            self.assertEqual(history[-1]["stop"], "round limit")
        run_searches([Search(c, True, False) for c in configs], False, False)
        self.assertEqual(fit.call_count, 54)

    @patch("castle.tune.train")
    @patch("castle.tune._prepare")
    @patch("castle.tune._fit_trial")
    def test_reuse_and_cleanup(self, fit, prepare, train) -> None:
        fit.return_value = (
            EvaluationMetrics(accuracy=0.8, ce_loss=1, concept_alignment=None),
            1,
        )
        initial = self.config("linear")
        tune(initial)
        old = train.call_args.args[0].get_run_dir("train")
        old.mkdir(parents=True)
        source = initial.get_run_dir("tune")
        (old / "config.yaml").write_text((source / "best.yaml").read_text())
        config = self.config("linear", run_name="new", reuse_from=["initial"])
        config.method.search_space["alpha"].reverse()
        dry = Search(config, False, True)
        self.assertEqual(run_searches([dry], False, False), [(0, 5, 0)])
        self.assertFalse(config.get_run_dir("tune").exists())
        tune(config)
        self.assertEqual(fit.call_count, 5)
        best = train.call_args.args[0]
        output = best.get_run_dir("train")
        output.mkdir(parents=True)
        (output / "config.yaml").write_text(
            (config.get_run_dir("tune") / "best.yaml").read_text()
        )
        metrics = dict(accuracy=0.8, ce_loss=1, concept_alignment=None)
        for i in range(1, 6):
            trial = output / f"trial-{i}"
            trial.mkdir()
            (trial / "model.ckpt").write_bytes(b"checkpoint")
            (trial / "metrics.yaml").write_text(
                yaml.safe_dump(dict(train=metrics, val=metrics))
            )
            if i == 5:
                with self.assertRaises(FileNotFoundError):
                    remove_previous_winners(config, best)
                self.assertTrue(old.exists())
            (trial / "model.test.yaml").write_text(
                yaml.safe_dump(metrics | dict(temperature=1, uncalibrated_ce_loss=1))
            )
        remove_previous_winners(config, best)
        self.assertFalse(old.exists())
        self.assertTrue((source / "results.csv").exists())
        self.assertTrue(output.exists())
        config.batch_size *= 2
        with self.assertRaisesRegex(ValueError, "Incompatible tuning source"):
            Search(config, False, True)
