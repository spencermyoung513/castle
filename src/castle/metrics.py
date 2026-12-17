import torch
from pydantic import BaseModel
from scipy.linalg import qr


class EvaluationMetrics(BaseModel):
    accuracy: float
    concept_alignment: float | None
    ce_loss: float


class TestMetrics(EvaluationMetrics):
    temperature: float
    uncalibrated_ce_loss: float


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Minimize validation cross-entropy by bisection in inverse temperature."""
    logits = logits.double()
    if not logits.isfinite().all() or not len(labels):
        raise ValueError("Temperature fitting requires finite validation logits.")
    logits = logits - logits.amax(dim=1, keepdim=True)
    target = logits.gather(1, labels[:, None]).mean()
    # CE is convex in inverse temperature. Bound the search for separable data.
    low, high = 0.001, 1000.0
    for _ in range(32):
        scale = (low * high) ** 0.5
        expected = ((logits * scale).softmax(dim=1) * logits).sum(dim=1).mean()
        if expected == target:
            break
        if expected > target:
            high = scale
        else:
            low = scale
    return 1.0 / scale


def concept_basis(embeddings: torch.Tensor) -> torch.Tensor:
    # Pivoting puts independent directions first, even with duplicate concepts.
    concepts = embeddings.detach().cpu()
    Q, R, _ = qr(concepts.T.numpy(), mode="economic", pivoting=True)
    diagonal = torch.from_numpy(R).diagonal().abs()
    tolerance = torch.finfo(concepts.dtype).eps * max(concepts.shape)
    rank = int((diagonal > tolerance * diagonal[0]).sum()) if len(diagonal) else 0
    return torch.from_numpy(Q[:, :rank])


def weight_alignment(weight: torch.Tensor, basis: torch.Tensor) -> float:
    """Return ρ, the fraction of squared Frobenius norm in an orthonormal basis."""
    squared_norm = weight.square().sum()
    if squared_norm == 0:
        return 0.0
    return ((weight @ basis).square().sum() / squared_norm).item()
