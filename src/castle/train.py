from pathlib import Path

from tqdm import tqdm
import h5py
import torch
import yaml
from castle.configs import TrainConfig
from castle.datamodule import EmbeddingDataModule
from castle.enums import SupportedEncoder
from castle.models.encoder import VLMEncoder
from castle.models.registry import MODEL_REGISTRY, save_model
from argparse import ArgumentParser


def _encode_concepts(
    encoder_name: SupportedEncoder,
    concepts_path: Path,
    batch_size: int,
    device: str = "cpu",
) -> torch.Tensor:
    concepts = [x.strip() for x in concepts_path.read_text().splitlines()]
    encoder = VLMEncoder(encoder_name, device=device)
    embeddings = []
    for i in tqdm(range(0, len(concepts), batch_size), desc="Encoding concepts"):
        batch = concepts[i : i + batch_size]
        embeddings.append(encoder.encode_texts(batch))
    return torch.cat(embeddings, dim=0)


def train(config: TrainConfig):
    encoder_name = config.encoder.value
    print(f"Encoding concepts with {encoder_name}")
    concept_embeddings = _encode_concepts(
        config.encoder, config.concepts_path, config.batch_size, device=config.device
    )

    for split in ("train", "val", "test"):
        path = config.dataset.root_dir / f"{split}.hdf5"
        with h5py.File(path, "r") as handle:
            encoder = handle.attrs.get("encoder")
        if isinstance(encoder, bytes):
            encoder = encoder.decode("utf-8", errors="replace")
        if encoder is None:
            raise ValueError(
                f"{path} is missing encoder metadata. "
                "Regenerate the embeddings with `uv run embed "
                f"--dataset-dir {config.dataset.root_dir} "
                f"--encoder {encoder_name}`."
            )
        if not isinstance(encoder, str) or encoder != encoder_name:
            raise ValueError(
                f"{path} has embeddings from encoder {encoder!r}, "
                f"but training is configured to use {encoder_name!r}."
            )

    model_class = MODEL_REGISTRY[config.method.name]
    for trial_idx in range(config.num_trials):
        run_dir = config.runs_dir / config.run_name / f"trial-{trial_idx + 1}"
        run_dir.mkdir(parents=True, exist_ok=True)
        seed = config.seed + trial_idx

        print(f"Starting Trial {trial_idx + 1} (seed: {seed})")
        model = model_class(
            random_state=seed,
            concept_embeddings=concept_embeddings,
            device=config.device,
            **config.method.hparams,
        )
        datamodule = EmbeddingDataModule(
            root_dir=config.dataset.root_dir,
            batch_size=config.batch_size,
            device=config.device,
            seed=seed,
        )

        print(f"Fitting a {config.method.name.value} model...")
        model.fit(datamodule)

        print("Finished fitting. Computing validation metrics...")
        metrics = model.evaluate(datamodule, split="val")

        print(f"Validation metrics (Trial {trial_idx + 1}): {metrics}")
        save_model(model, run_dir / "model.ckpt")
        print(f"Saved model checkpoint to {run_dir / 'model.ckpt'}")


def main():
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    train(TrainConfig(**config))


if __name__ == "__main__":
    main()
