import torch
from pydantic import BaseModel


class EvaluationMetrics(BaseModel):
    accuracy: float
    concept_alignment: float | None
    ce_loss: float


def concept_basis(embeddings: torch.Tensor) -> torch.Tensor:
    # SVD gives a basis for the span even when concepts are redundant.
    concepts = embeddings.cpu()
    _, singular_values, Vh = torch.linalg.svd(concepts, full_matrices=False)
    tolerance = (
        torch.finfo(concepts.dtype).eps * max(concepts.shape) * singular_values.amax()
    )
    return Vh[singular_values > tolerance].T


def weight_alignment(weight: torch.Tensor, basis: torch.Tensor) -> float:
    """Return ρ, the fraction of squared Frobenius norm in an orthonormal basis."""
    squared_norm = weight.square().sum()
    if squared_norm == 0:
        return 0.0
    return ((weight @ basis).square().sum() / squared_norm).item()
