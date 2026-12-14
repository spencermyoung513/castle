from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import polars as pl

from castle.viewer import METRICS, find_sweeps, heatmap, summary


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
