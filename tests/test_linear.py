from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import h5py
import torch
import yaml

from castle.configs import TrainConfig
from castle.evaluate import main as evaluate
from castle.models.linear import LinearModel
from castle.models.registry import load_model
from castle.training import train


class LinearTests(TestCase):
    def test_train_with_and_without_concepts(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            settings = yaml.safe_load(
                Path("configs/cifar-10/class-name-concepts/linear.yaml").read_text()
            )
            settings.update(runs_dir=root, num_trials=1, batch_size=4, use_wandb=False)
            settings["dataset"]["root_dir"] = root
            X = torch.eye(3).repeat(8, 1)
            y = torch.arange(len(X)) % 3
            for split in ("train", "val", "test"):
                with h5py.File(root / f"{split}.hdf5", "w") as handle:
                    handle.attrs["encoder"] = settings["encoder"]
                    handle.attrs["num_classes"] = 3
                    handle["embeddings"] = X
                    handle["labels"] = y

            for with_concepts in (True, False):
                with self.subTest(with_concepts=with_concepts):
                    if not with_concepts:
                        settings.pop("concepts")
                    config = TrainConfig(**settings)
                    with patch(
                        "castle.training._encode_concepts", return_value=torch.eye(3)
                    ) as encode:
                        train(config)
                        self.assertEqual(encode.call_count, int(with_concepts))

                    source = "class-name-concepts" if with_concepts else "none"
                    run = root / "cifar-10" / source / "linear/train/baseline"
                    snapshot = yaml.safe_load((run / "config.yaml").read_text())
                    self.assertEqual(snapshot, config.model_dump(mode="json"))
                    with self.assertRaises(FileExistsError):
                        train(config)
                    output = run / "trial-1"
                    model = load_model(output / "model.ckpt")
                    self.assertIsInstance(model, LinearModel)
                    logits = model.predict_class_logits(X)
                    probabilities = model.classifier.predict_proba(X.numpy())
                    torch.testing.assert_close(
                        logits.softmax(1),
                        torch.tensor(probabilities).double(),
                        rtol=1e-5,
                        atol=1e-7,
                    )
                    predictions = logits.argmax(dim=1)
                    self.assertTrue(torch.equal(predictions, y))
                    metrics = yaml.safe_load((output / "metrics.yaml").read_text())
                    alignment = metrics["train"]["concept_alignment"]
                    self.assertEqual(alignment, model.concept_alignment)
                    if with_concepts:
                        self.assertAlmostEqual(alignment, 1.0)
                    else:
                        self.assertIsNone(alignment)
                    self.assertEqual(metrics["val"]["accuracy"], 1.0)
                    test = output / "model.test.yaml"
                    self.assertFalse(test.exists())
                    args = [
                        "evaluate",
                        "--ckpt",
                        str(output / "model.ckpt"),
                        "--dataset-dir",
                        str(root),
                    ]
                    with patch("sys.argv", args), patch("wandb.Api") as api:
                        evaluate()
                        api.assert_not_called()
                    self.assertEqual(yaml.safe_load(test.read_text())["accuracy"], 1.0)
                    (output / "model.wandb").write_text("team/project/id")
                    with (
                        patch("sys.argv", args + ["--wandb"]),
                        patch("wandb.Api") as api,
                    ):
                        evaluate()
                        api.return_value.run.assert_called_once_with("team/project/id")
                        summary = api.return_value.run.return_value.summary
                        summary.__setitem__.assert_any_call("test_acc", 1.0)
                        summary.update.assert_called_once()

    def test_alignment_with_redundant_concepts(self) -> None:
        concepts = torch.tensor([[1.0, 0.0], [2.0, 0.0]])
        model = LinearModel(seed=1, concept_embeddings=concepts)
        X = torch.tensor([[3.0, 4.0], [-3.0, -4.0]])
        model.classifier.coef_ = X.numpy()
        self.assertAlmostEqual(model.concept_alignment, 0.36)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.ckpt"
            model.save(path)
            self.assertAlmostEqual(LinearModel.load(path).concept_alignment, 0.36)
