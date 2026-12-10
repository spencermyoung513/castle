from pathlib import Path

import torch
from abc import ABC, abstractmethod


class ConceptModel(ABC):
    @abstractmethod
    def load(self, path: Path): ...

    @abstractmethod
    def save(self, path: Path): ...

    @abstractmethod
    def fit(self, X: torch.Tensor, y: torch.Tensor): ...

    @abstractmethod
    def predict_class_logits(self, X: torch.Tensor) -> torch.Tensor: ...
