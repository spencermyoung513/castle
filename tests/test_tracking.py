from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from castle.configs import TrainConfig
from castle.training import _tracking_run


class TrackingTests(TestCase):
    def test_search_groups(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ("train", "val", "test"):
                (root / f"{split}.hdf5").touch()
            config = TrainConfig.model_validate(
                {
                    "run_name": "initial",
                    "runs_dir": root,
                    "dataset": {"name": "cifar-10", "root_dir": root, "shots": 4},
                    "encoder": "google/siglip2-base-patch16-224",
                    "method": {"name": "linear", "hparams": {}},
                }
            )
            sweep = config.get_run_dir("tune")
            with patch("wandb.init") as init:
                trial = config.get_run_dir("train") / "trial-1"
                with _tracking_run(config, 0, trial, False, None) as run:
                    self.assertIsNone(run)
                config.use_wandb = True
                with _tracking_run(config, 0, sweep, True, None) as run:
                    self.assertIsNone(run)
                init.assert_not_called()
                config.run_name = "initial-best"
                output = config.get_run_dir("train")
                for idx in range(2):
                    trial = output / f"trial-{idx + 1}"
                    _tracking_run(config, idx, trial, False, "initial")
                first, second = [call.kwargs for call in init.call_args_list]
                self.assertEqual(first["group"], second["group"])
                self.assertNotEqual(first["name"], second["name"])
                self.assertEqual(first["job_type"], "winner")
                self.assertEqual(first["config"]["shots"], 4)
                self.assertEqual(first["config"]["alpha"], 1e-4)
                self.assertEqual(second["config"]["seed"], 1999)
                _tracking_run(config, 0, trial, False, None)
                self.assertEqual(init.call_args.kwargs["job_type"], "train")
