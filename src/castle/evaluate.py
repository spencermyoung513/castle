from __future__ import annotations

import csv
from argparse import ArgumentParser, Namespace
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml

from castle.classifiers import (
    Classifier,
    ConceptRegularizedLinearClassifier,
    LinearClassifier,
    PostHocCBMClassifier,
)
from castle.configs import TrainingConfig
from castle.helpers import cast_to_float32_matrix


def kshot_configs(root: Path = Path(".")) -> list[Path]:
    return sorted((root / "configs/cifar10").glob("*-shot/*.yaml"))


def _concept_regularized(config: TrainingConfig) -> bool:
    return (
        config.model.concepts is not None
        and config.model.classifier_type != "post-hoc-cbm"
    )


def saved_models(config: TrainingConfig) -> list[Path]:
    """Lightning checkpoints for the concept head, joblib files for the others."""
    base = config.run.ckpt_dir / config.run.name
    if _concept_regularized(config):
        return sorted(base.glob("version_*/best_val_loss.ckpt"))
    return sorted(base.glob("version_*/model.joblib"))


def method_name(config: TrainingConfig) -> str:
    concepts = config.model.concepts
    uses_class_names = concepts is not None and "class" in concepts.stem
    if config.model.classifier_type == "post-hoc-cbm":
        if uses_class_names:
            return "post-hoc-cbm-class-names"
        return "post-hoc-cbm"
    if concepts is None:
        return "unconstrained"
    if uses_class_names:
        return "class-names"
    return "concepts"


# Subspace used for norm preservation. Class-name runs are measured here too,
# so the column is the same quantity for every method.
CONCEPT_SUBSPACE = Path("data/cifar_concepts.txt")


def _load_state_dict(path: Path) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return checkpoint["state_dict"]


def subspace_norm_preservation(weight: torch.Tensor, basis: torch.Tensor) -> float:
    """Fraction of ``||W||_F`` retained by the projection onto ``span(basis)``.

    Matches the training decomposition ``P = (W @ Q) @ Q.T``.
    """
    projection = (weight @ basis) @ basis.T
    weight_norm = torch.linalg.vector_norm(weight)
    if float(weight_norm) == 0.0:
        return float("nan")
    return float(torch.linalg.vector_norm(projection) / weight_norm)


def concept_subspace_basis(config_paths: list[Path]) -> torch.Tensor:
    """Orthonormal concept basis saved by a run trained on ``CONCEPT_SUBSPACE``."""
    for config_path in config_paths:
        with config_path.open() as f:
            config = TrainingConfig(**yaml.safe_load(f))
        if config.model.concepts != CONCEPT_SUBSPACE:
            continue
        if not _concept_regularized(config):
            continue
        checkpoints = saved_models(config)
        if not checkpoints:
            continue
        state = _load_state_dict(checkpoints[0])
        basis = state.get("concept_basis")
        if basis is not None:
            return basis.detach().cpu()
    raise FileNotFoundError(
        f"No checkpoint with a concept basis for {CONCEPT_SUBSPACE}"
    )


def build_concept_classifier(
    state: dict[str, torch.Tensor],
) -> ConceptRegularizedLinearClassifier:
    """Rebuild a concept-regularized head from a Lightning checkpoint."""
    weight = state["linear.weight"]
    num_classes, _ = weight.shape
    model = ConceptRegularizedLinearClassifier(
        embed_dim=weight.shape[1],
        concept_embeddings=state["concept_embeddings"],
        num_classes=num_classes,
        device="cpu",
    )
    model.load_state_dict(state)
    return model


def load_model(config: TrainingConfig, path: Path) -> Classifier:
    if _concept_regularized(config):
        return build_concept_classifier(_load_state_dict(path))
    if config.model.classifier_type == "post-hoc-cbm":
        return PostHocCBMClassifier.load(path)
    return LinearClassifier.load(path)


def load_test_split(
    encoder_name: str,
    data_dir: Path,
    cache_dir: Path,
) -> tuple[torch.Tensor, torch.Tensor]:
    path = cache_dir / encoder_name.replace("/", "_") / data_dir.name / "test.hdf5"
    if not path.is_file():
        raise FileNotFoundError(f"test embeddings not found: {path}")
    with h5py.File(path, "r") as f:
        embeddings = torch.from_numpy(np.asarray(f["embeddings"][:], dtype=np.float32))
        labels = torch.from_numpy(np.asarray(f["labels"][:], dtype=np.int64))
    return embeddings, labels


def score_classifier(
    model: Classifier,
    embeddings: np.ndarray,
    labels: np.ndarray,
    device: str,
    batch_size: int,
) -> tuple[float, float]:
    """Return (accuracy, mean negative log-likelihood) over every test example."""
    if isinstance(model, torch.nn.Module):
        model = model.to(device).eval()
    embeddings = np.asarray(embeddings, dtype=np.float32)
    labels = np.asarray(labels)
    total_correct = 0
    total_nll = 0.0
    n = int(labels.shape[0])
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        x = embeddings[start:end]
        y = labels[start:end]
        proba = model.predict_class_probs(x)
        pred = model.predict_class_indices(x)
        total_correct += int(np.sum(pred == y))
        picked = proba[np.arange(end - start), y]
        total_nll += float(-np.log(np.clip(picked, 1e-12, None)).sum())
    return total_correct / n, total_nll / n


def evaluate_configs(
    config_paths: list[Path],
    device: str = "cpu",
    batch_size: int = 1024,
) -> tuple[list[dict[str, object]], list[str]]:
    splits: dict[tuple[str, str, str], tuple[torch.Tensor, torch.Tensor]] = {}
    rows: list[dict[str, object]] = []
    missing: list[str] = []
    concept_basis = concept_subspace_basis(config_paths)

    for config_path in config_paths:
        with config_path.open() as f:
            config = TrainingConfig(**yaml.safe_load(f))
        checkpoints = saved_models(config)
        if not checkpoints:
            missing.append(str(config_path))
            continue

        key = (
            config.model.encoder,
            str(config.data.data_dir),
            str(config.data.cache_dir),
        )
        if key not in splits:
            splits[key] = load_test_split(
                config.model.encoder,
                config.data.data_dir,
                config.data.cache_dir,
            )
        embeddings, labels = splits[key]
        method = method_name(config)

        embeddings_np = embeddings.numpy()
        labels_np = labels.numpy()
        for checkpoint in checkpoints:
            model = load_model(config, checkpoint)
            accuracy, ce_loss = score_classifier(
                model, embeddings_np, labels_np, device=device, batch_size=batch_size
            )
            # Use this run's own basis when it was trained on the concept bank
            # so the QR matches the checkpoint exactly.
            if (
                isinstance(model, ConceptRegularizedLinearClassifier)
                and config.model.concepts == CONCEPT_SUBSPACE
            ):
                basis = model.concept_basis.detach().cpu()
            else:
                basis = concept_basis
            weight = cast_to_float32_matrix(model.w_hat)
            preservation = subspace_norm_preservation(weight, basis)
            version = checkpoint.parent.name
            rows.append(
                {
                    "config": str(config_path),
                    "name": config.run.name,
                    "version": version,
                    "k_shots": config.data.k_shots
                    if config.data.k_shots is not None
                    else "full",
                    "method": method,
                    "gamma": config.optimizer.gamma,
                    "lmbda": config.optimizer.lmbda,
                    "alpha": config.optimizer.alpha,
                    "test_acc": accuracy,
                    "test_ce_loss": ce_loss,
                    "norm_preservation": preservation,
                    "n_test": int(labels.shape[0]),
                    "checkpoint": str(checkpoint),
                }
            )
            print(
                f"{config.run.name} {version}: "
                f"acc={accuracy * 100:.2f}%  ce={ce_loss:.4f}  "
                f"norm_preservation={preservation:.4f}",
                flush=True,
            )
    return rows, missing


def write_results(rows: list[dict[str, object]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "config",
        "name",
        "version",
        "k_shots",
        "method",
        "gamma",
        "lmbda",
        "alpha",
        "test_acc",
        "test_ce_loss",
        "norm_preservation",
        "n_test",
        "checkpoint",
    ]
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _sort_key(row: dict[str, object]) -> tuple:
    method_order = {
        "unconstrained": 0,
        "class-names": 1,
        "concepts": 2,
        "post-hoc-cbm": 3,
        "post-hoc-cbm-class-names": 4,
    }
    k = row["k_shots"]
    k_key = int(k) if isinstance(k, int) else 10**9
    return (
        k_key,
        method_order.get(str(row["method"]), 9),
        float(row["gamma"]),
        float(row["lmbda"]),
        str(row["name"]),
    )


def parse_args() -> Namespace:
    parser = ArgumentParser(description="Evaluate checkpoints on the CIFAR test split.")
    parser.add_argument(
        "--config",
        nargs="*",
        default=None,
        help="Training configs to evaluate. Defaults to every CIFAR-10 k-shot config.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("logs/cifar10_kshot_test.csv"),
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=1024)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.config:
        config_paths = [Path(p) for p in args.config]
    else:
        config_paths = kshot_configs()
    if not config_paths:
        raise SystemExit("No configs to evaluate.")

    rows, missing = evaluate_configs(
        config_paths,
        device=args.device,
        batch_size=args.batch_size,
    )
    rows.sort(key=_sort_key)
    write_results(rows, args.output)
    print(f"\nWrote {len(rows)} results to {args.output}")
    if missing:
        print(f"Skipped {len(missing)} configs with no saved model:")
        for path in missing:
            print(f"  {path}")


if __name__ == "__main__":
    main()
