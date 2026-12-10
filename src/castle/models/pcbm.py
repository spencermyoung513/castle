from pathlib import Path
from typing import Self

import joblib

import torch
from sklearn.linear_model import SGDClassifier
from castle.models.base import ConceptModel
from castle.datamodule import EmbeddingDataModule


class PostHocConceptBottleneckModel(ConceptModel):
    def __init__(self, random_state: int, alpha: float, l1_ratio: float):
        self.classifier = SGDClassifier(
            random_state=random_state,
            loss="log_loss",
            alpha=alpha,
            l1_ratio=l1_ratio,
            verbose=0,
            penalty="elasticnet",
            max_iter=10000,
        )

    def load(self, path: Path):
        self.classifier = joblib.load(path)

    def save(self, path: Path):
        joblib.dump(self.classifier, path)

    def fit(self, datamodule: EmbeddingDataModule) -> Self:
        datamodule.setup(stage="fit")
        X, y = datamodule._train_ds[:]
        self.classifier.fit(X.numpy(), y.numpy())
        return self

    def predict_class_logits(self, X: torch.Tensor) -> torch.Tensor:
        return torch.tensor(self.classifier.decision_function(X.numpy()))
