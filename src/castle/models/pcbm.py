from pathlib import Path
from typing import Self

import joblib
import lightning as L
import numpy as np
import torch
from lightning.pytorch.loggers import Logger
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import log_loss
from torch import nn
from torch.nn import functional as F

from castle.datamodule import EmbeddingDataModule
from castle.models.base import ConceptModel, log_classification_metrics


class PostHocConceptBottleneckModel(ConceptModel):
    def __init__(
        self,
        seed: int,
        concept_embeddings: torch.Tensor,
        *,
        alpha: float,
        l1_ratio: float,
        device: str,
    ):
        super().__init__(
            seed=seed,
            concept_embeddings=concept_embeddings,
            device=device,
        )
        self.classifier = SGDClassifier(
            random_state=seed,
            loss="log_loss",
            alpha=alpha,
            l1_ratio=l1_ratio,
            verbose=0,
            penalty="elasticnet",
            max_iter=10000,
        )

    @classmethod
    def load(
        cls,
        path: Path,
        *,
        device: str = "cpu",
        concept_embeddings: torch.Tensor | None = None,
    ) -> Self:
        checkpoint = joblib.load(path)
        return cls._from_checkpoint(
            checkpoint, device=device, concept_embeddings=concept_embeddings
        )

    @classmethod
    def _from_checkpoint(
        cls,
        checkpoint: dict | SGDClassifier,
        *,
        device: str,
        concept_embeddings: torch.Tensor | None,
    ) -> Self:
        if isinstance(checkpoint, SGDClassifier):
            classifier = checkpoint
            if concept_embeddings is None:
                raise ValueError(
                    "Legacy checkpoints require the original concept embeddings."
                )
        else:
            classifier = checkpoint["classifier"]
            concept_embeddings = torch.from_numpy(checkpoint["concept_embeddings"])

        model = cls(
            seed=classifier.random_state,
            concept_embeddings=concept_embeddings.to(device),
            alpha=classifier.alpha,
            l1_ratio=classifier.l1_ratio,
            device=device,
        )
        model.classifier = classifier
        return model

    def _checkpoint(self) -> dict:
        return {
            "classifier": self.classifier,
            "concept_embeddings": self.concept_embeddings.detach().cpu().numpy(),
        }

    def save(self, path: Path):
        joblib.dump(self._checkpoint(), path)

    @torch.inference_mode()
    def fit(
        self, datamodule: EmbeddingDataModule, *, logger: Logger | None = None
    ) -> Self:
        datamodule.setup(stage="fit")
        assert datamodule._train_ds is not None
        C, y = [], []
        for X_batch, y_batch in datamodule.train_dataloader():
            C.append(torch.matmul(X_batch.to(self.device), self.concept_embeddings.T))
            y.append(y_batch)
        C = torch.cat(C, dim=0).cpu().numpy()
        y = torch.cat(y, dim=0).cpu().numpy()
        self.classifier.fit(C, y)
        if logger is not None:
            loss, correct = self._score_concepts(C, y)
            val = self.evaluate(datamodule, split="val")
            logger.log_metrics(
                {
                    "train/ce-loss": loss / len(y),
                    "train/acc": correct / len(y),
                    "train/concept-alignment": self.concept_alignment,
                    "val/ce-loss": val.ce_loss,
                    "val/acc": val.accuracy,
                }
            )
        return self

    def _score_concepts(self, C: np.ndarray, y: np.ndarray) -> tuple[float, int]:
        probabilities = self.classifier.predict_proba(C)
        loss = log_loss(
            y, probabilities, labels=self.classifier.classes_, normalize=False
        )
        correct = int(np.count_nonzero(self.classifier.predict(C) == y))
        return float(loss), correct

    def _score_batch(self, X: torch.Tensor, y: torch.Tensor) -> tuple[float, int]:
        C = (X.to(self.device) @ self.concept_embeddings.T).cpu().numpy()
        return self._score_concepts(C, y.cpu().numpy())

    @torch.inference_mode()
    def predict_class_logits(self, X: torch.Tensor) -> torch.Tensor:
        C = torch.matmul(X.to(self.device), self.concept_embeddings.T)
        logits = torch.tensor(self.classifier.decision_function(C.cpu().numpy()))
        if logits.ndim == 1:
            return torch.stack((torch.zeros_like(logits), logits), dim=1)
        return logits

    @property
    def concept_alignment(self) -> float | None:
        return 1.0


class _HybridHead(L.LightningModule):
    concept_embeddings: torch.Tensor
    concept_weight: torch.Tensor
    concept_bias: torch.Tensor
    concept_basis: torch.Tensor | None

    def __init__(
        self,
        classifier: SGDClassifier,
        concept_embeddings: torch.Tensor,
        *,
        seed: int,
        lr: float,
        l2_penalty: float,
    ):
        super().__init__()
        self.lr = lr
        self.l2_penalty = l2_penalty
        self.register_buffer("concept_embeddings", concept_embeddings.detach())
        self.register_buffer("concept_basis", None, persistent=False)
        self.register_buffer(
            "concept_weight", torch.as_tensor(classifier.coef_, dtype=torch.float32)
        )
        self.register_buffer(
            "concept_bias", torch.as_tensor(classifier.intercept_, dtype=torch.float32)
        )
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.residual_classifier = nn.Linear(
                concept_embeddings.shape[1],
                len(classifier.classes_),
                dtype=torch.float32,
            )

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        C = torch.matmul(X, self.concept_embeddings.T)
        concept_logits = F.linear(C, self.concept_weight, self.concept_bias)
        if concept_logits.shape[1] == 1:
            # scikit-learn stores a single margin for the positive class.
            concept_logits = torch.cat(
                (torch.zeros_like(concept_logits), concept_logits), dim=1
            )
        return concept_logits + self.residual_classifier(X)

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        X_batch, y_batch = batch
        logits = self(X_batch)
        loss = F.cross_entropy(logits, y_batch)
        penalty = self.residual_classifier.weight.square().mean()
        objective = loss + self.l2_penalty * penalty
        if self.logger is not None:
            log_classification_metrics(self, "train", logits, y_batch, loss)
            self.log(
                "train/objective",
                objective,
                on_step=False,
                on_epoch=True,
                batch_size=len(y_batch),
            )
        return objective

    def validation_step(self, batch: tuple[torch.Tensor, torch.Tensor]) -> None:
        X, y = batch
        logits = self(X)
        log_classification_metrics(self, "val", logits, y, F.cross_entropy(logits, y))

    @torch.no_grad()
    def concept_alignment(self) -> float:
        if self.concept_basis is None:
            # SVD gives a basis for the span even when concepts are redundant.
            concepts = self.concept_embeddings.cpu()
            _, singular_values, Vh = torch.linalg.svd(concepts, full_matrices=False)
            tolerance = (
                torch.finfo(concepts.dtype).eps
                * max(concepts.shape)
                * singular_values.amax()
            )
            self.concept_basis = Vh[singular_values > tolerance].T.to(self.device)

        concept_weight = self.concept_weight @ self.concept_embeddings
        if concept_weight.shape[0] == 1:
            concept_weight = torch.cat(
                (torch.zeros_like(concept_weight), concept_weight)
            )
        weight = concept_weight + self.residual_classifier.weight
        weight_norm = weight.norm()
        if weight_norm == 0:
            return 0.0
        return ((weight @ self.concept_basis).norm() / weight_norm).item()

    def on_train_epoch_end(self) -> None:
        if self.logger is not None:
            self.log("train/concept-alignment", self.concept_alignment())

    def configure_optimizers(self) -> torch.optim.AdamW:
        return torch.optim.AdamW(
            self.residual_classifier.parameters(), lr=self.lr, weight_decay=0.0
        )


class HybridPostHocConceptBottleneckModel(PostHocConceptBottleneckModel):
    def __init__(
        self,
        seed: int,
        concept_embeddings: torch.Tensor,
        *,
        alpha: float,
        l1_ratio: float,
        device: str,
        num_epochs: int = 20,
        lr: float = 0.01,
        l2_penalty: float = 0.001,
    ):
        super().__init__(
            seed=seed,
            concept_embeddings=concept_embeddings,
            alpha=alpha,
            l1_ratio=l1_ratio,
            device=device,
        )
        self.num_epochs = num_epochs
        self.lr = lr
        self.l2_penalty = l2_penalty
        self._head: _HybridHead | None = None

    def _init_head(self) -> _HybridHead:
        return _HybridHead(
            self.classifier,
            self.concept_embeddings,
            seed=self.seed,
            lr=self.lr,
            l2_penalty=self.l2_penalty,
        )

    def fit(
        self, datamodule: EmbeddingDataModule, *, logger: Logger | None = None
    ) -> Self:
        if self.num_epochs < 0:
            raise ValueError("num_epochs must be non-negative.")
        self._head = None
        super().fit(datamodule)
        head = self._init_head()
        device = torch.device(self.device)
        if self.num_epochs > 0:
            trainer = L.Trainer(
                accelerator=device.type,
                devices=[device.index or 0] if device.type == "cuda" else 1,
                max_epochs=self.num_epochs,
                logger=logger if logger is not None else False,
                num_sanity_val_steps=0,
                enable_checkpointing=False,
                enable_model_summary=False,
            )
            trainer.fit(
                head,
                train_dataloaders=datamodule.train_dataloader(),
                val_dataloaders=datamodule.val_dataloader()
                if logger is not None
                else None,
            )
            head.trainer = None
        self._head = head.to(device).eval()
        if logger is not None and self.num_epochs == 0:
            train = self.evaluate(datamodule, split="train")
            val = self.evaluate(datamodule, split="val")
            penalty = head.residual_classifier.weight.detach().square().mean().item()
            logger.log_metrics(
                {
                    "train/ce-loss": train.ce_loss,
                    "train/objective": train.ce_loss + self.l2_penalty * penalty,
                    "train/acc": train.accuracy,
                    "train/concept-alignment": train.concept_alignment,
                    "val/ce-loss": val.ce_loss,
                    "val/acc": val.accuracy,
                }
            )
        return self

    @torch.inference_mode()
    def predict_class_logits(self, X: torch.Tensor) -> torch.Tensor:
        if self._head is None:
            raise ValueError("Fit the hybrid model before predicting.")
        return self._head(X.to(self.device)).cpu()

    def _score_batch(self, X: torch.Tensor, y: torch.Tensor) -> tuple[float, int]:
        return ConceptModel._score_batch(self, X, y)

    @property
    def concept_alignment(self) -> float | None:
        if self._head is None:
            return None
        return self._head.concept_alignment()

    def _checkpoint(self) -> dict:
        if self._head is None:
            raise ValueError("Fit the hybrid model before saving.")
        checkpoint = super()._checkpoint()
        checkpoint["residual_classifier"] = {
            name: value.detach().cpu().numpy()
            for name, value in self._head.residual_classifier.state_dict().items()
        }
        checkpoint["residual_hparams"] = {
            "num_epochs": self.num_epochs,
            "lr": self.lr,
            "l2_penalty": self.l2_penalty,
        }
        return checkpoint

    @classmethod
    def _from_checkpoint(
        cls,
        checkpoint: dict | SGDClassifier,
        *,
        device: str,
        concept_embeddings: torch.Tensor | None,
    ) -> Self:
        if not isinstance(checkpoint, dict) or "residual_classifier" not in checkpoint:
            raise ValueError("Hybrid checkpoints require residual classifier weights.")
        model = super()._from_checkpoint(
            checkpoint, device=device, concept_embeddings=concept_embeddings
        )
        hparams = checkpoint["residual_hparams"]
        model.num_epochs = hparams["num_epochs"]
        model.lr = hparams["lr"]
        model.l2_penalty = hparams["l2_penalty"]
        head = model._init_head()
        head.residual_classifier.load_state_dict(
            {
                name: torch.from_numpy(value)
                for name, value in checkpoint["residual_classifier"].items()
            }
        )
        model._head = head.to(device).eval()
        return model
