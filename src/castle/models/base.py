from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal, Self

import lightning as L
import numpy as np
import torch
from lightning.pytorch.callbacks import EarlyStopping
from lightning.pytorch.loggers import Logger
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import log_loss
from torch.nn import functional as F
from tqdm import tqdm

from castle.datamodule import EmbeddingDataModule
from castle.metrics import EvaluationMetrics


class ConceptModel(ABC):
    def __init__(self, seed: int, concept_embeddings: torch.Tensor | None, device: str):
        self.seed = seed
        self.concept_embeddings = concept_embeddings
        self.device = device

    @classmethod
    @abstractmethod
    def load(cls, path: Path, *, device: str = "cpu") -> Self: ...

    @abstractmethod
    def save(self, path: Path): ...

    @abstractmethod
    def fit(
        self, datamodule: EmbeddingDataModule, *, logger: Logger | None = None
    ) -> ConceptModel: ...

    @torch.inference_mode()
    def evaluate(
        self,
        datamodule: EmbeddingDataModule,
        split: Literal["train", "val", "test"] = "val",
    ) -> EvaluationMetrics:
        if split == "train":
            datamodule.setup(stage="fit")
            dataloader = datamodule.train_dataloader()
        elif split == "val":
            datamodule.setup(stage="validate")
            dataloader = datamodule.val_dataloader()
        else:
            datamodule.setup(stage="test")
            dataloader = datamodule.test_dataloader()

        loss = 0.0
        correct = 0
        total = 0
        for X_batch, y_batch in tqdm(dataloader, desc=f"Evaluating on {split} set"):
            batch_loss, batch_correct = self._score_batch(X_batch, y_batch)
            loss += batch_loss
            correct += batch_correct
            total += len(y_batch)
        return EvaluationMetrics(
            accuracy=correct / total,
            concept_alignment=self.concept_alignment,
            ce_loss=loss / total,
        )

    def _score_batch(self, X: torch.Tensor, y: torch.Tensor) -> tuple[float, int]:
        logits = self.predict_class_logits(X)
        return (
            F.cross_entropy(logits, y, reduction="sum").item(),
            int((logits.argmax(dim=1) == y).sum().item()),
        )

    @abstractmethod
    def predict_class_logits(self, X: torch.Tensor) -> torch.Tensor: ...

    @property
    @abstractmethod
    def concept_alignment(self) -> float | None: ...

    def fit_metrics(self) -> dict[str, int | float]:
        return {}


class SGDModel(ConceptModel):
    classifier: SGDClassifier

    @abstractmethod
    def _features(self, X: torch.Tensor) -> torch.Tensor: ...

    @torch.inference_mode()
    def fit(
        self, datamodule: EmbeddingDataModule, *, logger: Logger | None = None
    ) -> Self:
        datamodule.setup(stage="fit")
        assert datamodule._train_ds is not None
        features, y = [], []
        for X_batch, y_batch in datamodule.train_dataloader():
            features.append(self._features(X_batch))
            y.append(y_batch)
        features = torch.cat(features, dim=0).cpu().numpy()
        y = torch.cat(y, dim=0).cpu().numpy()
        self.classifier.fit(features, y)
        if logger is not None:
            loss, correct = self._score_features(features, y)
            val = self.evaluate(datamodule, split="val")
            metrics = {
                "train/ce-loss": loss / len(y),
                "train/acc": correct / len(y),
                "val/ce-loss": val.ce_loss,
                "val/acc": val.accuracy,
            }
            if self.concept_alignment is not None:
                metrics["train/concept-alignment"] = self.concept_alignment
            logger.log_metrics(metrics)
        return self

    def _score_features(self, features: np.ndarray, y: np.ndarray) -> tuple[float, int]:
        probabilities = self.classifier.predict_proba(features)
        loss = log_loss(
            y, probabilities, labels=self.classifier.classes_, normalize=False
        )
        correct = int(np.count_nonzero(self.classifier.predict(features) == y))
        return float(loss), correct

    def _score_batch(self, X: torch.Tensor, y: torch.Tensor) -> tuple[float, int]:
        features = self._features(X).cpu().numpy()
        return self._score_features(features, y.cpu().numpy())

    @torch.inference_mode()
    def predict_class_logits(self, X: torch.Tensor) -> torch.Tensor:
        features = self._features(X)
        logits = torch.tensor(self.classifier.decision_function(features.cpu().numpy()))
        if logits.ndim == 1:
            return torch.stack((torch.zeros_like(logits), logits), dim=1)
        # SGDClassifier normalizes one-vs-rest sigmoid probabilities across classes.
        return torch.nn.functional.logsigmoid(logits.double())

    def fit_metrics(self) -> dict[str, int | float]:
        return {"sklearn/n-iter": int(self.classifier.n_iter_)}


def log_classification_metrics(
    module: L.LightningModule,
    split: Literal["train", "val"],
    logits: torch.Tensor,
    y: torch.Tensor,
    loss: torch.Tensor,
) -> None:
    module.log(
        f"{split}/ce-loss",
        loss,
        prog_bar=True,
        logger=module.logger is not None,
        on_step=False,
        on_epoch=True,
        batch_size=len(y),
    )
    if split == "val" or module.logger is not None:
        module.log(
            f"{split}/acc",
            (logits.argmax(dim=1) == y).float().mean(),
            logger=module.logger is not None,
            on_step=False,
            on_epoch=True,
            batch_size=len(y),
        )


class _BestWeights(L.Callback):
    def __init__(self) -> None:
        self.accuracy = -float("inf")
        self.epoch = 0
        self.weights: dict[str, torch.Tensor] = {}

    def on_validation_end(
        self, trainer: L.Trainer, pl_module: L.LightningModule
    ) -> None:
        accuracy = trainer.callback_metrics["val/acc"].item()
        if accuracy > self.accuracy:
            self.accuracy = accuracy
            self.epoch = trainer.current_epoch + 1
            self.weights = {
                name: value.detach().clone()
                for name, value in pl_module.state_dict().items()
            }


def fit_head(
    head: L.LightningModule,
    datamodule: EmbeddingDataModule,
    *,
    device: torch.device,
    num_epochs: int,
    patience: int,
    min_delta: float,
    logger: Logger | None,
) -> None:
    if patience < 0 or min_delta < 0:
        raise ValueError("patience and min_delta must be nonnegative.")
    best = _BestWeights()
    stopping = EarlyStopping(
        monitor="val/acc", mode="max", patience=patience, min_delta=min_delta
    )
    trainer = L.Trainer(
        accelerator=device.type,
        devices=[device.index or 0] if device.type == "cuda" else 1,
        max_epochs=num_epochs,
        callbacks=[best, stopping],
        logger=logger if logger is not None else False,
        num_sanity_val_steps=0,
        enable_checkpointing=False,
        enable_model_summary=False,
    )
    trainer.fit(
        head,
        train_dataloaders=datamodule.train_dataloader(),
        val_dataloaders=datamodule.val_dataloader(),
    )
    head.trainer = None
    if not best.weights:
        raise ValueError("No usable validation accuracy during training.")
    head.load_state_dict(best.weights)
    if logger is not None:
        logger.log_metrics(
            {"best_epoch": best.epoch, "optimizer_steps": trainer.global_step}
        )
