from __future__ import annotations

import math
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import torch
import torch.nn.functional as F
import lightning as L
from sklearn.linear_model import SGDClassifier
from torch import nn
from jaxtyping import Float, Int
from castle.helpers import cast_to_float32_matrix

LearningRateSchedule = Literal["constant", "optimal", "invscaling", "adaptive"]


class Classifier(ABC):
    """Generic inference interface for classifiers."""

    @abstractmethod
    def predict_class_indices(
        self, features: Float[np.ndarray, "n d"]
    ) -> Int[np.ndarray, " n"]: ...

    @abstractmethod
    def predict_class_probs(
        self, features: Float[np.ndarray, "n d"]
    ) -> Float[np.ndarray, "n c"]: ...

    @property
    @abstractmethod
    def w_hat(self) -> Float[np.ndarray, "c d"]: ...


class _SGDClassifier(Classifier):
    """Base class for classifiers that use sklearn's SGDClassifier under the hood."""

    def __init__(
        self,
        *,
        alpha: float,
        reg_type: Literal["l2", "l1", "elasticnet"],
        l1_ratio: float,
        lr_schedule: LearningRateSchedule,
        eta0: float,
        max_iter: int,
        tol: float,
        seed: int,
    ):
        """Initialize an `_SGDClassifier` with the given hyperparameters.

        Args:
            alpha: Coefficient for the regularization term used in sklearn's `SGDClassifier`.
            reg_type: Type of weight regularization to apply during training ("l2", "l1", or "elasticnet").
            l1_ratio: Elastic-net mixing term to use when `reg_type = "elasticnet"` (1 recovers L1, 0 recovers L2).
            lr_schedule: SGD learning rate schedule that sklearn should use. `"optimal"` ignores `eta0`.
            eta0: Initial learning rate (if using a `constant`, `invscaling`, or `adaptive` schedule).
            max_iter: Maximum number of passes allowed over the training set before stopping.
            tol: Stopping tolerance for determining convergence.
            seed: Seed used by sklearn to shuffle the training examples.
        """
        super().__init__()
        self.alpha = alpha
        self.reg_type = reg_type
        self.l1_ratio = l1_ratio
        self.lr_schedule = lr_schedule
        self.eta0 = eta0
        self.max_iter = max_iter
        self.tol = tol
        self.seed = seed
        self._clf: SGDClassifier | None = None

    def _featurize(
        self, embeddings: Float[np.ndarray | torch.Tensor, "n embed_dim"]
    ) -> Float[np.ndarray, "n feature_dim"]:
        """Convert input embeddings to features for a linear classifier.

        By default, this method just ensures the embeddings are a float32 numpy matrix.
        Override to implement a custom featurization scheme (such as is used in PCBM).
        """
        return cast_to_float32_matrix(embeddings)

    def fit(
        self,
        embeddings: Float[np.ndarray | torch.Tensor, "n embed_dim"],
        labels: Int[np.ndarray, " n"],
    ) -> _SGDClassifier:
        features = self._featurize(embeddings)
        y = np.asarray(labels)
        if y.ndim != 1:
            raise ValueError(f"labels must be 1-D, got shape {tuple(y.shape)}")
        if len(y) != len(features):
            raise ValueError(f"got {len(features)} embeddings and {len(y)} labels")

        kwargs = dict(
            loss="log_loss",
            penalty=self.reg_type,
            alpha=self.alpha,
            max_iter=self.max_iter,
            tol=self.tol,
            random_state=self.seed,
            learning_rate=self.lr_schedule,
        )
        if self.reg_type == "elasticnet":
            kwargs["l1_ratio"] = self.l1_ratio
        if self.lr_schedule != "optimal":
            kwargs["eta0"] = self.eta0
        self._clf = SGDClassifier(**kwargs)
        self._clf.fit(features, y)
        return self

    def _estimator(self) -> SGDClassifier:
        if self._clf is None:
            raise RuntimeError(f"{type(self).__name__} must be fitted before use")
        return self._clf

    def predict_class_indices(
        self, embeddings: Float[np.ndarray | torch.Tensor, "n embed_dim"]
    ) -> Int[np.ndarray, " n"]:
        return self._estimator().predict(self._featurize(embeddings))

    def predict_class_probs(
        self, embeddings: Float[np.ndarray | torch.Tensor, "n embed_dim"]
    ) -> Float[np.ndarray, "n num_classes"]:
        return self._estimator().predict_proba(self._featurize(embeddings))

    @property
    def w_hat(self) -> Float[np.ndarray, "num_classes feature_dim"]:
        return cast_to_float32_matrix(self._estimator().coef_)

    def save(self, path: str | Path) -> None:
        """Pickle this model and save it at the provided path."""
        self._estimator()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> _SGDClassifier:
        model = joblib.load(path)
        if not isinstance(model, cls):
            raise TypeError(f"expected {cls.__name__}, loaded {type(model).__name__}")
        return model


class LinearClassifier(_SGDClassifier):
    """L2-regularized logistic regression model to use on top of neural embeddings."""

    def __init__(
        self,
        alpha: float = 1e-4,
        *,
        lr_schedule: LearningRateSchedule = "optimal",
        eta0: float = 0.0,
        max_iter: int = 1000,
        tol: float = 1e-3,
        seed: int = 0,
    ):
        """Initialize a `LinearClassifier`.

        Args:
            alpha: L2 penalty coefficient passed to sklearn's `SGDClassifier`.
            lr_schedule: SGD learning rate schedule to use. `"optimal"` ignores `eta0`.
            eta0: Initial learning rate for `constant`, `invscaling`, and `adaptive` schedules.
            max_iter: Maximum number of passes over the training set.
            tol: Stopping tolerance for determining convergence.
            seed: Seed used by sklearn to shuffle the training examples.
        """
        super().__init__(
            alpha=alpha,
            reg_type="l2",
            l1_ratio=0.0,
            lr_schedule=lr_schedule,
            eta0=eta0,
            max_iter=max_iter,
            tol=tol,
            seed=seed,
        )


class PostHocCBMClassifier(_SGDClassifier):
    """Post-hoc concept bottleneck model (https://arxiv.org/pdf/2205.15480).

    This class "projects" input embeddings onto concept vectors using cosine similarity,
    then fits an sklearn `SGDClassifier` (with elasticnet regularization) on the concept
    projections.

    We do our best to match exactly the implementation in the original paper. This motivates
    the use of sklearn with elasticnet regularization and an auto-tuned learning rate.
    """

    def __init__(
        self,
        concept_embeddings: Float[np.ndarray | torch.Tensor, "num_concepts embed_dim"],
        alpha: float = 1e-4,
        *,
        l1_ratio: float = 0.99,
        lr_schedule: LearningRateSchedule = "optimal",
        eta0: float = 0.0,
        max_iter: int = 1000,
        tol: float = 1e-3,
        seed: int = 0,
    ):
        """Initialize a `PostHocCBMClassifier`.

        Args:
            concept_embeddings: Concept vectors of shape `(num_concepts, embed_dim)`.
            alpha: Elastic-net penalty coefficient passed to sklearn's `SGDClassifier`.
            l1_ratio: Elastic-net mixing term to use. Defaults to 0.99.
            lr_schedule: SGD learning rate schedule to use. `"optimal"` ignores `eta0`.
            eta0: Initial learning rate for `constant`, `invscaling`, and `adaptive` schedules.
            max_iter: Maximum number of passes over the training set.
            tol: Stopping tolerance for determining convergence.
            seed: Seed used by sklearn to shuffle the training examples.
        """
        super().__init__(
            alpha=alpha,
            reg_type="elasticnet",
            l1_ratio=l1_ratio,
            lr_schedule=lr_schedule,
            eta0=eta0,
            max_iter=max_iter,
            tol=tol,
            seed=seed,
        )
        self.concept_embeddings = cast_to_float32_matrix(concept_embeddings)

    def _featurize(
        self, embeddings: Float[np.ndarray | torch.Tensor, "n embed_dim"]
    ) -> Float[np.ndarray, "n num_concepts"]:
        embeddings = cast_to_float32_matrix(embeddings)
        if embeddings.shape[1] != self.concept_embeddings.shape[1]:
            raise ValueError(
                f"embedding dim {embeddings.shape[1]} != "
                f"concept dim {self.concept_embeddings.shape[1]}"
            )
        return embeddings @ self.concept_embeddings.T

    @property
    def w_hat(self) -> Float[np.ndarray, "num_classes embed_dim"]:
        return cast_to_float32_matrix(self._estimator().coef_ @ self.concept_embeddings)


class ConceptRegularizedLinearClassifier(L.LightningModule, Classifier):
    """Linear classifier (logistic regression) with concept-based weight regularization.

    The learned class weights are split into two parts: the projection onto the concept
    subspace and the residual of that projection. The projection is penalized with a
    weight of `lmbda` and the residual is penalized with a weight of `lmbda * gamma`.
    Larger values of `gamma` pull the classifier toward only using concepts to predict.

    Due to the custom regularization scheme, this class is implemented as a LightningModule
    instead of an `_SGDClassifier` subclass.
    """

    def __init__(
        self,
        num_classes: int,
        embed_dim: int,
        concept_embeddings: Float[np.ndarray | torch.Tensor, "num_concepts embed_dim"],
        *,
        device: str = "cpu",
        learning_rate: float = 1e-3,
        lmbda: float = 0.01,
        gamma: float = 1.0,
        warmup_ratio: float = 0.05,
    ):
        """Initialize a `ConceptRegularizedLinearClassifier`.

        Args:
            num_classes: Number of classes.
            embed_dim: Dimension of the input embeddings.
            concept_embeddings: Embeddings of the concepts to regularize against.
            device: Accelerator to use for the model. Defaults to "cpu".
            learning_rate: Learning rate. Defaults to 1e-3.
            lmbda: L2 penalty to apply to the projected weights (bias excluded). Defaults to 0.01.
            gamma: Multiplier to apply extra L2 penalty to the concept residual. Defaults to 1.0 (no extra weight).
            warmup_ratio: Percentage of training steps to use for linear warmup.
        """
        super().__init__()
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.lmbda = lmbda
        self.gamma = gamma
        self.warmup_ratio = warmup_ratio

        concept_embeddings_tensor = self._get_concepts_tensor(concept_embeddings)
        if concept_embeddings_tensor.shape[1] != embed_dim:
            raise ValueError(
                f"concept embed dim {concept_embeddings_tensor.shape[1]} != data embed dim {embed_dim}"
            )
        self.linear = nn.Linear(embed_dim, num_classes, bias=True)
        self.register_buffer("concept_embeddings", concept_embeddings_tensor)
        concept_basis, _ = torch.linalg.qr(concept_embeddings_tensor.T)
        self.register_buffer("concept_basis", concept_basis)
        self.to(torch.device(device))

    def forward(
        self, x: Float[torch.Tensor, "n embed_dim"]
    ) -> Float[torch.Tensor, "n num_classes"]:
        return self.linear(x)

    def training_step(
        self,
        batch: tuple[Float[torch.Tensor, "n embed_dim"], Int[torch.Tensor, " n"]],
        *args,
        **kwargs,
    ) -> Float[torch.Tensor, ""]:
        x, y = batch
        logits: Float[torch.Tensor, "n num_classes"] = self(x)
        ce_loss = F.cross_entropy(logits, y)
        w_hat = self.linear.weight
        projection = (w_hat @ self.concept_basis) @ self.concept_basis.T
        residual = w_hat - projection
        weight_reg = self.lmbda * projection.pow(2).sum()
        concept_reg = self.lmbda * self.gamma * residual.pow(2).sum()

        total_loss = ce_loss + weight_reg + concept_reg
        acc = (logits.argmax(dim=-1) == y).float().mean()
        weight_norm = torch.linalg.vector_norm(w_hat)
        concept_alignment = torch.linalg.vector_norm(projection) / weight_norm
        self.log("train/total-loss", total_loss)
        self.log("train/ce-loss", ce_loss)
        self.log("train/weight-norm", weight_norm)
        self.log("train/concept-alignment", concept_alignment)
        self.log("train/acc", acc)
        return total_loss

    def validation_step(
        self,
        batch: tuple[Float[torch.Tensor, "n embed_dim"], Int[torch.Tensor, " n"]],
        *args,
        **kwargs,
    ) -> Float[torch.Tensor, ""]:
        x, y = batch
        logits: Float[torch.Tensor, "n num_classes"] = self(x)
        ce_loss = F.cross_entropy(logits, y)
        acc = (logits.argmax(dim=-1) == y).float().mean()
        self.log("val/ce-loss", ce_loss, prog_bar=True)
        self.log("val/acc", acc, prog_bar=True)
        return ce_loss

    def test_step(
        self,
        batch: tuple[Float[torch.Tensor, "n embed_dim"], Int[torch.Tensor, " n"]],
        *args,
        **kwargs,
    ) -> Float[torch.Tensor, ""]:
        x, y = batch
        logits: Float[torch.Tensor, "n num_classes"] = self(x)
        ce_loss = F.cross_entropy(logits, y)
        acc = (logits.argmax(dim=-1) == y).float().mean()
        self.log("test/ce-loss", ce_loss)
        self.log("test/acc", acc)
        return ce_loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(), lr=self.learning_rate, weight_decay=0.0
        )

        total_steps = self.trainer.estimated_stepping_batches
        warmup_steps = max(1, int(total_steps * self.warmup_ratio))

        def lr_lambda(current_step: int) -> float:
            if current_step < warmup_steps:
                return float(current_step + 1) / float(warmup_steps)
            progress = float(current_step - warmup_steps) / float(
                max(1, total_steps - warmup_steps)
            )
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
            },
        }

    def _get_class_logits(
        self, features: Float[np.ndarray | torch.Tensor, "n embed_dim"]
    ) -> Float[np.ndarray, "n num_classes"]:
        features = cast_to_float32_matrix(features)
        inputs = torch.from_numpy(features).to(self.linear.weight.device)
        with torch.inference_mode():
            logits = self.forward(inputs)
        return logits.detach().float().cpu().numpy()

    def predict_class_indices(
        self, features: Float[np.ndarray | torch.Tensor, "n embed_dim"]
    ) -> Int[np.ndarray, " n"]:
        return self._get_class_logits(features).argmax(axis=1)

    def predict_class_probs(
        self, features: Float[np.ndarray | torch.Tensor, "n embed_dim"]
    ) -> Float[np.ndarray, "n num_classes"]:
        logits = self._get_class_logits(features)
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)

    @property
    def w_hat(self) -> Float[np.ndarray, "num_classes embed_dim"]:
        return self.linear.weight.detach().float().cpu().numpy()

    def _get_concepts_tensor(
        concept_embeddings: Float[np.ndarray | torch.Tensor, "num_concepts embed_dim"],
    ) -> Float[torch.Tensor, "num_concepts embed_dim"]:
        if isinstance(concept_embeddings, torch.Tensor):
            embeddings = concept_embeddings.detach().float().cpu()
        else:
            embeddings = torch.from_numpy(
                np.asarray(concept_embeddings, dtype=np.float32)
            )
        if embeddings.ndim != 2:
            raise ValueError(
                f"concept_embeddings must be 2-D, got shape {tuple(embeddings.shape)}"
            )
        return embeddings
