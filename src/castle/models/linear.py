from abc import abstractmethod
from pathlib import Path
from typing import Self

import joblib
import numpy as np
import torch
from lightning.pytorch.loggers import Logger
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import log_loss

from castle.datamodule import EmbeddingDataModule
from castle.metrics import concept_basis, weight_alignment
from castle.models.base import ConceptModel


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


class LinearModel(SGDModel):
    def __init__(
        self,
        seed: int,
        concept_embeddings: torch.Tensor | None = None,
        *,
        alpha: float = 1e-4,
        device: str = "cpu",
    ) -> None:
        super().__init__(
            seed=seed, concept_embeddings=concept_embeddings, device=device
        )
        self.concept_basis = (
            concept_basis(concept_embeddings)
            if concept_embeddings is not None
            else None
        )
        self.classifier = SGDClassifier(
            random_state=seed,
            loss="log_loss",
            alpha=alpha,
            max_iter=10000,
        )

    def _features(self, X: torch.Tensor) -> torch.Tensor:
        return X

    @property
    def concept_alignment(self) -> float | None:
        if self.concept_basis is None or not hasattr(self.classifier, "coef_"):
            return None
        weight = torch.from_numpy(self.classifier.coef_)
        return weight_alignment(weight, self.concept_basis.to(weight))

    def save(self, path: Path) -> None:
        basis = self.concept_basis
        joblib.dump(
            {
                "classifier": self.classifier,
                "concept_basis": basis.numpy() if basis is not None else None,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path, *, device: str = "cpu") -> Self:
        checkpoint = joblib.load(path)
        if isinstance(checkpoint, SGDClassifier):
            classifier, basis = checkpoint, None
        else:
            classifier = checkpoint["classifier"]
            basis = checkpoint["concept_basis"]
        model = cls(seed=classifier.random_state, alpha=classifier.alpha, device=device)
        if basis is not None:
            model.concept_basis = torch.from_numpy(basis)
        model.classifier = classifier
        return model
