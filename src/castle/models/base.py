from __future__ import annotations
from pathlib import Path
from typing import Self, Literal
from castle.metrics import EvaluationMetrics

import torch
from abc import ABC, abstractmethod
from tqdm import tqdm

from castle.datamodule import EmbeddingDataModule


class ConceptModel(ABC):
    def __init__(self, seed: int, concept_embeddings: torch.Tensor, device: str):
        self.seed = seed
        self.concept_embeddings = concept_embeddings
        self.device = device

    @classmethod
    @abstractmethod
    def load(cls, path: Path, *, device: str = "cpu") -> Self: ...

    @abstractmethod
    def save(self, path: Path): ...

    @abstractmethod
    def fit(self, datamodule: EmbeddingDataModule) -> ConceptModel: ...

    def evaluate(
        self, datamodule: EmbeddingDataModule, split: Literal["val", "test"] = "val"
    ) -> EvaluationMetrics:
        stage = "validate" if split == "val" else "test"
        datamodule.setup(stage=stage)
        dataloader = (
            datamodule.val_dataloader()
            if split == "val"
            else datamodule.test_dataloader()
        )
        correct = 0
        total = 0
        for X_batch, y_batch in tqdm(dataloader, desc=f"Evaluating on {split} set"):
            logits = self.predict_class_logits(X_batch)
            correct += torch.eq(logits.argmax(dim=1), y_batch).sum().item()
            total += len(y_batch)
        return EvaluationMetrics(
            accuracy=correct / total, concept_alignment=self.concept_alignment
        )

    @abstractmethod
    def predict_class_logits(self, X: torch.Tensor) -> torch.Tensor: ...

    @property
    @abstractmethod
    def concept_alignment(self) -> float | None: ...
