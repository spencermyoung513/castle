import math

import torch
from torch import nn
import torch.nn.functional as F
import lightning as L


class LinearClassifier(L.LightningModule):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        device: str = "cpu",
        learning_rate: float = 1e-3,
        lmbda: float = 0.01,
        warmup_ratio: float = 0.05,
    ):
        """Initialize a `LinearClassifier`.

        Args:
            input_dim: Dimension of the input features.
            num_classes: Number of classes.
            device: Accelerator to use for the model. Defaults to "cpu".
            learning_rate: Learning rate. Defaults to 1e-3.
            lmbda: L2 penalty on linear weights (bias excluded). Defaults to 0.01.
            warmup_ratio: Percentage of training steps to use for linear warmup.
        """
        super().__init__()
        self.linear = nn.Linear(input_dim, num_classes, bias=True).to(
            torch.device(device)
        )
        self.learning_rate = learning_rate
        self.lmbda = lmbda
        self.warmup_ratio = warmup_ratio

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.linear(x)
        return logits

    def training_step(
        self, batch: tuple[torch.Tensor, torch.LongTensor], *args, **kwargs
    ):
        x, y = batch
        logits: torch.Tensor = self(x)
        ce_loss = F.cross_entropy(logits, y)
        weight_reg = self.lmbda * self.linear.weight.pow(2).sum()
        total_loss = ce_loss + weight_reg
        acc = (logits.argmax(dim=-1) == y).float().mean()
        self.log("train/total-loss", total_loss)
        self.log("train/ce-loss", ce_loss)
        self.log("train/weight-reg", weight_reg)
        self.log("train/acc", acc)
        return total_loss

    def validation_step(
        self, batch: tuple[torch.Tensor, torch.LongTensor], *args, **kwargs
    ):
        x, y = batch
        logits: torch.Tensor = self(x)
        ce_loss = F.cross_entropy(logits, y)
        acc = (logits.argmax(dim=-1) == y).float().mean()
        self.log("val/ce-loss", ce_loss, prog_bar=True)
        self.log("val/acc", acc, prog_bar=True)
        return ce_loss

    def test_step(self, batch: tuple[torch.Tensor, torch.LongTensor], *args, **kwargs):
        x, y = batch
        logits: torch.Tensor = self(x)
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


class ConceptRegularizedLinearClassifier(LinearClassifier):
    """Modified objective that penalizes the norm of the residual of the projection onto concept subspace."""

    def __init__(
        self,
        input_dim: int,
        concept_embeddings: torch.Tensor,
        num_classes: int,
        device: str = "cpu",
        learning_rate: float = 1e-3,
        lmbda: float = 0.01,
        gamma: float = 1.0,
        warmup_ratio: float = 0.05,
    ):
        """Initialize a `ConceptRegularizedLinearClassifier`.

        Args:
            input_dim: Dimension of the input features.
            concept_embeddings: Embeddings of the concepts to regularize against.
            num_classes: Number of classes.
            device: Accelerator to use for the model. Defaults to "cpu".
            learning_rate: Learning rate. Defaults to 1e-3.
            lmbda: L2 penalty on linear weights (bias excluded). Defaults to 0.01.
            gamma: Strength of concept regularization. Defaults to 1.0.
            warmup_ratio: Percentage of training steps to use for linear warmup.
        """
        super().__init__(
            input_dim=input_dim,
            num_classes=num_classes,
            device=device,
            learning_rate=learning_rate,
            lmbda=lmbda,
            warmup_ratio=warmup_ratio,
        )
        self.gamma = gamma
        if concept_embeddings.ndim != 2:
            raise ValueError(
                f"concept_embeddings must be 2-D, got shape {tuple(concept_embeddings.shape)}"
            )
        self.register_buffer("concept_embeddings", concept_embeddings)
        basis, _ = torch.linalg.qr(concept_embeddings.T)
        self.register_buffer("concept_basis", basis)

    def training_step(
        self, batch: tuple[torch.Tensor, torch.LongTensor], *args, **kwargs
    ):
        x, y = batch
        logits: torch.Tensor = self(x)
        ce_loss = F.cross_entropy(logits, y)
        Q = self.concept_basis
        projection = (self.linear.weight @ Q) @ Q.T
        residual = self.linear.weight - projection
        weight_reg = self.lmbda * projection.pow(2).sum()
        concept_reg = self.lmbda * self.gamma * residual.pow(2).sum()

        total_loss = ce_loss + weight_reg + concept_reg
        acc = (logits.argmax(dim=-1) == y).float().mean()
        self.log("train/total-loss", total_loss)
        self.log("train/ce-loss", ce_loss)
        self.log("train/weight-reg", weight_reg)
        self.log("train/concept-reg", concept_reg)
        self.log("train/acc", acc)
        return total_loss
