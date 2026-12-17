from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import polars as pl

from castle.apps.hparam_sweep_viewer import METRICS, find_sweeps, heatmap, summary


class TestViewer(TestCase):
    def test_sweep_directories(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for source in ("class-name-concepts", "lf-cbm-concepts"):
                path = root / "cifar-10" / source / "creg/tune/initial"
                path.mkdir(parents=True)
                config = Path("configs/cifar-10") / source / "tune/creg.yaml"
                (path / "config.yaml").write_text(config.read_text())
            legacy = root / "creg-tuning"
            legacy.mkdir()
            (legacy / "config.yaml").write_text(config.read_text())
            runs = find_sweeps(root)["cifar-10"]
            self.assertEqual(list(runs["lf-cbm-concepts"]["creg"]), ["initial"])
            for source in ("class-name-concepts", "lf-cbm-concepts"):
                self.assertEqual(
                    runs[source]["creg"]["initial"],
                    root / "cifar-10" / source / "creg/tune/initial",
                )

    def test_expanded_grid(self) -> None:
        space = {"gamma": [1, 2], "lmbda": [1, 2]}
        history = [{"added": {"gamma": 20, "lmbda": 0.1}}]
        results = pl.DataFrame(
            {
                "candidate": [3, 5],
                "seed": [1, 1],
                **{name: [0.7, 0.9] for name in METRICS},
            }
        )
        data = summary(space, results, history)
        self.assertEqual(data.height, 9)
        scored = data.filter(pl.col("trials") > 0).sort("candidate")
        self.assertEqual(scored.select("gamma", "lmbda").rows(), [(2, 1), (1, 0.1)])

    def test_partial_slice(self) -> None:
        space = {"z": [1, 2], "y": [0, 0.5], "x": [10, 20]}
        results = pl.DataFrame(
            {
                "candidate": [1, 1, 3],
                "seed": [1, 2, 1],
                **{name: [0.5, 1.0, 0.25] for name in METRICS},
            }
        )
        data = summary(space, results).filter(pl.col("z") == 1)
        self.assertEqual(data.height, 4)
        fig = heatmap(data, space, "y", "x", "val_acc", 2)
        labels = [text.get_text() for text in fig.axes[0].texts]
        self.assertEqual(labels, ["0.75", "0.25\n(1/2)", "—", "—"])

    def test_single_parameter(self) -> None:
        space = {"alpha": [0.1, 0.01, 0.001]}
        results = pl.DataFrame(
            {
                "candidate": [1, 1, 3],
                "seed": [1, 2, 1],
                **{name: [0.5, 1.0, 0.25] for name in METRICS},
            }
        )
        fig = heatmap(summary(space, results), space, "alpha", None, "val_acc", 2)
        ax = fig.axes[0]
        self.assertEqual(ax.get_xlabel(), "alpha")
        self.assertEqual(len(ax.get_yticks()), 0)
        labels = [text.get_text() for text in ax.texts]
        self.assertEqual(labels, ["0.75", "—", "0.25\n(1/2)"])

    def test_heatmap_precision(self) -> None:
        space = {"x": [1, 2, 3, 4], "y": [0]}
        data = pl.DataFrame(
            {
                "x": space["x"],
                "y": [0] * 4,
                "trials": [1] * 4,
                "val_ce_mean": [0.12345678, 0.000123456, 1.2e-8, 12345.6789],
            }
        )
        fig = heatmap(data, space, "x", "y", "val_ce", 1)
        labels = [text.get_text() for text in fig.axes[0].texts]
        self.assertEqual(labels, ["0.123457", "0.000123", "1.2e-08", "12345.68"])
