from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
from PIL import Image
from tqdm import tqdm

from castle.enums import SupportedEncoder
from castle.models.encoder import VLMEncoder

SPLITS = ("train", "val", "test")
DEFAULT_BATCH_SIZE = 64


def _write_split(
    path: Path,
    samples: list[tuple[Path, int]],
    class_names: list[str],
    encoder: VLMEncoder,
    batch_size: int,
):
    with h5py.File(path, "w") as handle:
        embeddings = handle.create_dataset(
            "embeddings", shape=(len(samples), encoder.embed_dim), dtype="float32"
        )
        labels = handle.create_dataset("labels", shape=(len(samples),), dtype="int64")
        handle.create_dataset("label_key", data=class_names, dtype=h5py.string_dtype())
        handle.attrs["encoder"] = encoder.model_name.value
        handle.attrs["embed_dim"] = encoder.embed_dim
        handle.attrs["num_classes"] = len(class_names)

        for start in tqdm(
            range(0, len(samples), batch_size),
            desc=f"Encoding {path.stem}",
            unit="batch",
        ):
            batch = samples[start : start + batch_size]
            images = []
            for image_path, _ in batch:
                with Image.open(image_path) as image:
                    images.append(image.convert("RGB"))

            end = start + len(batch)
            embeddings[start:end] = encoder.encode_images(images).cpu().float().numpy()
            labels[start:end] = [label for _, label in batch]


def embed_dataset(
    root_dir: Path, encoder: VLMEncoder, *, batch_size: int = DEFAULT_BATCH_SIZE
):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    root_dir = Path(root_dir)
    class_dirs = {
        split: sorted(path for path in (root_dir / split).iterdir() if path.is_dir())
        for split in SPLITS
    }
    class_names = sorted({path.name for paths in class_dirs.values() for path in paths})
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    image_extensions = Image.registered_extensions()
    samples = {
        split: [
            (path, class_to_idx[class_dir.name])
            for class_dir in paths
            for path in sorted(class_dir.iterdir())
            if path.is_file() and path.suffix.lower() in image_extensions
        ]
        for split, paths in class_dirs.items()
    }
    if not any(samples.values()):
        raise ValueError(f"No images found in the dataset at {root_dir}")

    with TemporaryDirectory(dir=root_dir) as temp_dir:
        for split in SPLITS:
            _write_split(
                Path(temp_dir) / f"{split}.hdf5",
                samples[split],
                class_names,
                encoder,
                batch_size,
            )
        for split in SPLITS:
            filename = f"{split}.hdf5"
            (Path(temp_dir) / filename).replace(root_dir / filename)


def main():
    parser = ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument(
        "--encoder",
        choices=[encoder.value for encoder in SupportedEncoder],
        default=SupportedEncoder.SIGLIP2_BASE_PATCH16_224.value,
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    args = parser.parse_args()
    embed_dataset(
        args.dataset_dir,
        VLMEncoder(SupportedEncoder(args.encoder), device=args.device),
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
