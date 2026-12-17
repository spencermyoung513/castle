from pathlib import Path
from shutil import copyfile

from sklearn.model_selection import train_test_split
from torchvision.datasets.utils import download_and_extract_archive
from tqdm import tqdm


_CUB200_URL = "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz"
_CUB200_MD5 = "97eceeb196236b17998738112f37df78"


def _read_metadata(path: Path) -> dict[int, str]:
    with path.open() as file:
        return {int(idx): value for idx, value in (line.split() for line in file)}


def main(
    output_dir: str,
    val_size: float = 0.1,
    seed: int = 1998,
) -> None:
    out_path = Path(output_dir)
    raw_dir = out_path / "_raw"
    dataset_dir = raw_dir / "CUB_200_2011"

    print("Downloading CUB-200-2011...")
    download_and_extract_archive(_CUB200_URL, str(raw_dir), md5=_CUB200_MD5)

    images = _read_metadata(dataset_dir / "images.txt")
    split = _read_metadata(dataset_dir / "train_test_split.txt")
    if images.keys() != split.keys() or set(split.values()) != {"0", "1"}:
        raise ValueError("Invalid CUB-200-2011 train/test metadata.")

    # Keep the official test set and split the training images by species.
    train_full = [idx for idx in images if split[idx] == "1"]
    test_idx = [idx for idx in images if split[idx] == "0"]
    train_idx, val_idx = train_test_split(
        train_full,
        test_size=val_size,
        random_state=seed,
        stratify=[Path(images[idx]).parent.name for idx in train_full],
    )

    def _save_subset(subset_indices: list[int], split_name: str) -> None:
        for idx in tqdm(subset_indices, desc=f"Organizing / saving {split_name}"):
            image = Path(images[idx])
            save_path = out_path / split_name / image
            save_path.parent.mkdir(parents=True, exist_ok=True)
            copyfile(dataset_dir / "images" / image, save_path)

            # A different seed or validation fraction can move an image between splits.
            if split_name != "test":
                other_split = "val" if split_name == "train" else "train"
                (out_path / other_split / image).unlink(missing_ok=True)

    _save_subset(train_idx, "train")
    _save_subset(val_idx, "val")
    _save_subset(test_idx, "test")

    print(f"\nDone! Dataset exported to: {out_path.resolve()}")


if __name__ == "__main__":
    main(
        output_dir="data/cub-200-2011",
        val_size=0.1,
        seed=1998,
    )
