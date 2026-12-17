import json
from pathlib import Path
from shutil import copyfile

from sklearn.model_selection import train_test_split
from torchvision.datasets import Food101
from torchvision.datasets.utils import download_url
from tqdm import tqdm


_ANNOTATIONS = (
    "https://raw.githubusercontent.com/HamzaFarhan/"
    "Food-Name-Classification-and-Ingredients-Prediction/HEAD/ingredient101/annotations"
)


def _concepts(root: Path) -> list[str]:
    raw = root / "_raw"
    for name, checksum in (
        ("classes.txt", "03ddaaa5597a532ff62ef9ba503d738d"),
        ("ingredients.txt", "93b42dc67c2157c51a20b7cd2958d15e"),
    ):
        download_url(f"{_ANNOTATIONS}/{name}", str(raw), md5=checksum)

    classes = sorted((raw / "classes.txt").read_text().splitlines())
    recipes = (raw / "ingredients.txt").read_text().splitlines()
    ingredients = {item.strip() for line in recipes for item in line.split(",")}
    if (
        len(classes) != 101
        or len(recipes) != 101
        or len(ingredients) != 446
        or "" in ingredients
    ):
        raise ValueError("Unexpected Ingredients101 annotations")
    names = [name.replace("_", " ") for name in classes]
    (root / "class-names.txt").write_text("\n".join(names) + "\n")
    (root / "ingredients101.txt").write_text("\n".join(sorted(ingredients)) + "\n")
    return classes


def main(
    output_dir: str,
    val_size: float = 0.1,
    seed: int = 1998,
) -> None:
    root = Path(output_dir)
    raw = root / "_raw"
    raw.mkdir(parents=True, exist_ok=True)
    classes = _concepts(root)
    Food101._URL = "https://data.vision.ee.ethz.ch/cvl/food-101.tar.gz"
    dataset = Food101(str(raw), download=True)
    if classes != dataset.classes:
        raise ValueError("Ingredients101 and Food-101 classes differ")

    dataset_dir = raw / "food-101"

    def samples(split: str) -> list[Path]:
        metadata = json.loads((dataset_dir / "meta" / f"{split}.json").read_text())
        return [
            Path(f"{image}.jpg") for name in classes for image in sorted(metadata[name])
        ]

    full = samples("train")
    train, val = train_test_split(
        full,
        test_size=val_size,
        random_state=seed,
        stratify=[image.parent.name for image in full],
    )

    def _save_subset(images: list[Path], split_name: str) -> None:
        for image in tqdm(images, desc=f"Organizing / saving {split_name}"):
            source = dataset_dir / "images" / image
            target = root / split_name / image
            target.parent.mkdir(parents=True, exist_ok=True)
            # Avoid duplicating the archive's images when hard links are supported.
            if not target.exists():
                try:
                    target.hardlink_to(source)
                except OSError:
                    copyfile(source, target)

            if split_name != "test":
                other_split = "val" if split_name == "train" else "train"
                (root / other_split / image).unlink(missing_ok=True)

    _save_subset(train, "train")
    _save_subset(val, "val")
    _save_subset(samples("test"), "test")

    print(f"\nDone! Dataset exported to: {root.resolve()}")


if __name__ == "__main__":
    main(output_dir="data/food-101")
