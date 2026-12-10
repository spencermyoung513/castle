from __future__ import annotations
from pathlib import Path
from castle.metrics import EvaluationMetrics

import torch
from abc import ABC, abstractmethod

from castle.datamodule import EmbeddingDataModule


class ConceptModel(ABC):
    @abstractmethod
    def load(self, path: Path): ...

    @abstractmethod
    def save(self, path: Path): ...

    @abstractmethod
    def fit(self, datamodule: EmbeddingDataModule) -> ConceptModel: ...

    def validate(self, datamodule: EmbeddingDataModule) -> EvaluationMetrics:
        datamodule.setup(stage="validate")
        correct = 0
        total = 0
        for X_batch, y_batch in datamodule.val_dataloader():
            logits = self.predict_class_logits(X_batch)
            correct += torch.eq(logits.argmax(dim=1), y_batch).sum().item()
            total += len(y_batch)
        return EvaluationMetrics(accuracy=correct / total)

    @abstractmethod
    def predict_class_logits(self, X: torch.Tensor) -> torch.Tensor: ...
