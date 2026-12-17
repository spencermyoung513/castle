from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from castle.apps.results_viewer import (
    METHODS,
    boxplot,
    find_results,
    read_trials,
    read_winners,
)


class ResultsViewerTests(TestCase):
    def test_validation_winners(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for method in METHODS:
                suffix = "-matched" if method in ("creg", "pcbm-h") else ""
                search = root / method / "tune" / f"initial-expand-3{suffix}"
                search.mkdir(parents=True)
                (search / "config.yaml").write_text(
                    "method: {search_space: {alpha: [0.1]}}"
                )
                (search / "best.yaml").write_text(
                    "method: {hparams: {alpha: 0.01, lr: 0.1}}"
                )
                (search / "summary.csv").write_text(
                    "alpha,lr,val_acc_mean\n0.01,0.1,0.875\n0.1,0.1,0.80\n"
                )
            rows = read_winners(root)
            self.assertEqual([row["Method"] for row in rows], list(METHODS.values()))
            self.assertEqual(rows[0]["Validation accuracy"], "87.50%")
            self.assertEqual(rows[0]["Selected hyperparameters"], "alpha=0.01")
            self.assertEqual(rows[0]["Fixed hyperparameters"], "lr=0.1")

    def test_compare_final_trials(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "food-101-16shot" / "ingredients101"
            for method in METHODS:
                suffix = "-matched" if method in ("creg", "pcbm-h") else ""
                run = folder / method / "train" / f"initial-expand-3{suffix}-best"
                run.mkdir(parents=True)
                (run / "config.yaml").write_text("seed: 1999\nnum_trials: 5\n")
                for i in range(1, 6):
                    trial = run / f"trial-{i}"
                    trial.mkdir()
                    (trial / "model.test.yaml").write_text(f"accuracy: {i / 10}\n")

            self.assertEqual(
                find_results(root), {"food-101": {16: {"ingredients101": folder}}}
            )
            data = read_trials(folder, "accuracy")
            self.assertEqual(data.height, 20)
            self.assertEqual(data["seed"].to_list(), list(range(1999, 2004)) * 4)
            self.assertEqual(data["value"].to_list(), [0.1, 0.2, 0.3, 0.4, 0.5] * 4)
            chart = boxplot(data, "accuracy")
            encoding = chart.to_dict()["layer"][0]["encoding"]
            self.assertEqual(encoding["y"]["field"], "minimum")
            self.assertEqual(encoding["y2"]["field"], "maximum")
            fields = ["minimum", "q1", "median", "q3", "maximum"]
            self.assertEqual(
                chart.data.select(fields).row(0), (0.1, 0.2, 0.3, 0.4, 0.5)
            )
            (trial / "model.test.yaml").unlink()
            with self.assertRaises(FileNotFoundError):
                read_trials(folder, "accuracy")
