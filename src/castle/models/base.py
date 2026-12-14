from __future__ import annotations
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Self, Literal
import lightning as L
import torch
from lightning.pytorch.loggers import Logger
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
    if module.logger is not None:
        module.log(
            f"{split}/acc",
            (logits.argmax(dim=1) == y).float().mean(),
            on_step=False,
            on_epoch=True,
            batch_size=len(y),
        )
