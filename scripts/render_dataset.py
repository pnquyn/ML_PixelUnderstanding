from pathlib import Path

from ocrfree.data.rendering import render_split_dataset


def main() -> None:
    root = Path(".")
    render_split_dataset(root / "train.csv", "train", root / "renders")
    render_split_dataset(root / "val.csv", "val", root / "renders")


if __name__ == "__main__":
    main()
