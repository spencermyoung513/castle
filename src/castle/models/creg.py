from pathlib import Path
from typing import Self

import lightning as L
import torch
from torch import nn
from torch.nn import functional as F

from castle.datamodule import EmbeddingDataModule
from castle.models.base import ConceptModel


class CregHead(L.LightningModule):
    concept_basis: torch.Tensor

    def __init__(
        self,
        embed_dim: int,
        num_classes: int,
        concept_basis: torch.Tensor,
        *,
        seed: int,
        lr: float,
        lmbda: float,
        gamma: float,
    ):
        super().__init__()
        self.lr = lr
        self.lmbda = lmbda
        self.gamma = gamma
        self.register_buffer("concept_basis", concept_basis, persistent=False)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.linear = nn.Linear(embed_dim, num_classes, dtype=torch.float32)

    def __call__(self, X: torch.Tensor) -> torch.Tensor:
        return super().__call__(X)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.linear(X)

    def project_weights_to_concept_subspace(self) -> torch.Tensor:
        return (self.linear.weight @ self.concept_basis) @ self.concept_basis.T

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        X, y = batch
        W_C = self.project_weights_to_concept_subspace()
        W_C_perp = self.linear.weight - W_C
        penalty = W_C.square().sum() + self.gamma * W_C_perp.square().sum()
        return F.cross_entropy(self(X), y) + self.lmbda * penalty

    def configure_optimizers(self) -> torch.optim.AdamW:
        return torch.optim.AdamW(self.linear.parameters(), lr=self.lr, weight_decay=0.0)


class ConceptRegularizedModel(ConceptModel):
    def __init__(
        self,
        seed: int,
        concept_embeddings: torch.Tensor,
        *,
        device: str,
        num_epochs: int = 20,
        lr: float = 0.001,
        lmbda: float = 0.01,
        gamma: float = 1.0,
    ):
        if concept_embeddings.ndim != 2 or concept_embeddings.shape[1] == 0:
            raise ValueError(
                "Concept embeddings must have shape (num_concepts, embed_dim)."
            )
        if num_epochs < 1 or lr <= 0 or lmbda < 0 or gamma < 0:
            raise ValueError(
                "num_epochs and lr must be positive, and lmbda and gamma must be nonnegative."
            )
        concepts = concept_embeddings.detach().to(device="cpu", dtype=torch.float32)
        super().__init__(seed, concepts, device)
        self.num_epochs = num_epochs
        self.lr = lr
        self.lmbda = lmbda
        self.gamma = gamma
        self._classifier: CregHead | None = None

    def _init_head(self, num_classes: int) -> CregHead:
        concepts = self.concept_embeddings
        concept_basis, _ = torch.linalg.qr(concepts.T, mode="reduced")
        return CregHead(
            embed_dim=concepts.shape[1],
            num_classes=num_classes,
            concept_basis=concept_basis,
            seed=self.seed,
            lr=self.lr,
            lmbda=self.lmbda,
            gamma=self.gamma,
        )

    def fit(self, datamodule: EmbeddingDataModule) -> Self:
        datamodule.setup(stage="fit")
        if datamodule.embed_dim != self.concept_embeddings.shape[1]:
            raise ValueError("Concept and dataset embedding dimensions must match.")
        assert datamodule.num_classes is not None
        classifier = self._init_head(datamodule.num_classes)
        device = torch.device(self.device)
        trainer = L.Trainer(
            accelerator=device.type,
            devices=[device.index or 0] if device.type == "cuda" else 1,
            max_epochs=self.num_epochs,
            logger=False,
            enable_checkpointing=False,
            enable_model_summary=False,
        )
        trainer.fit(classifier, train_dataloaders=datamodule.train_dataloader())
        classifier.trainer = None
        self._classifier = classifier.to(device).eval()
        return self

    @property
    def classifier(self) -> CregHead:
        if self._classifier is None:
            raise ValueError("Fit the concept-regularized model before using it.")
        return self._classifier

    @torch.inference_mode()
    def predict_class_logits(self, X: torch.Tensor) -> torch.Tensor:
        return self.classifier(X.to(self.device)).cpu()

    @property
    @torch.inference_mode()
    def concept_alignment(self) -> float:
        classifier = self.classifier
        weight_norm = classifier.linear.weight.norm()
        if weight_norm == 0:
            return 0.0
        proj_weight_norm = classifier.project_weights_to_concept_subspace().norm()
        return (proj_weight_norm / weight_norm).item()

    def save(self, path: Path) -> None:
        head = self.classifier
        torch.save(
            {
                "seed": self.seed,
                "concept_embeddings": self.concept_embeddings,
                "num_epochs": self.num_epochs,
                "lr": self.lr,
                "lmbda": self.lmbda,
                "gamma": self.gamma,
                "linear": {
                    name: value.detach().cpu()
                    for name, value in head.linear.state_dict().items()
                },
            },
            path,
        )

    @classmethod
    def load(cls, path: Path, *, device: str = "cpu") -> Self:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        linear = checkpoint.pop("linear")
        if "seed" not in checkpoint:
            checkpoint["seed"] = checkpoint.pop("random_state")
        model = cls(**checkpoint, device=device)
        head = model._init_head(linear["weight"].shape[0])
        head.linear.load_state_dict(linear)
        model._classifier = head.to(device).eval()
        return model
