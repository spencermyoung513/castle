from pathlib import Path
from typing import Self

import joblib
import torch
from sklearn.linear_model import SGDClassifier

from castle.metrics import concept_basis, weight_alignment
from castle.models.base import SGDModel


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
