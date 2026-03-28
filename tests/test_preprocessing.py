import numpy as np
import pandas as pd
from PIL import Image

from ocrfree.data.preprocessing import (
    build_context_augment,
    build_target_augment,
    resize_and_pad,
)
from ocrfree.data.datasets import RenderedPairDataset, RenderedTargetDataset


def test_resize_and_pad_returns_expected_canvas() -> None:
    image = Image.fromarray(np.full((32, 200), 255, dtype=np.uint8))
    output = resize_and_pad(image, output_size=(32, 1024))
    assert output.size == (1024, 32)


def test_augment_builders_return_callables() -> None:
    context_aug = build_context_augment()
    target_aug = build_target_augment()
    assert callable(context_aug)
    assert callable(target_aug)


def test_rendered_datasets_apply_optional_augment(tmp_path) -> None:
    image_path = tmp_path / "sample.png"
    Image.fromarray(np.full((32, 220), 255, dtype=np.uint8)).save(image_path)
    manifest_path = tmp_path / "manifest.csv"
    pd.DataFrame(
        [
            {
                "id": 1,
                "language": "English",
                "max_width": 220,
                "context_path": str(image_path),
                "target_path": str(image_path),
            }
        ]
    ).to_csv(manifest_path, index=False)

    def zero_out(image: np.ndarray) -> np.ndarray:
        return np.zeros_like(image)

    target_dataset = RenderedTargetDataset(manifest_path, target_augment=zero_out)
    pair_dataset = RenderedPairDataset(
        manifest_path,
        context_augment=zero_out,
        target_augment=zero_out,
    )

    assert float(target_dataset[0]["target"].max()) == 0.0
    assert float(pair_dataset[0]["context"].max()) == 0.0
    assert float(pair_dataset[0]["target"].max()) == 0.0
