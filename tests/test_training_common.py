from pathlib import Path

import pandas as pd
from PIL import Image

from ocrfree.data.datasets import RenderedPairDataset, RenderedTargetDataset


def test_rendered_target_dataset_returns_target_and_id(tmp_path: Path) -> None:
    context = tmp_path / "context.png"
    target = tmp_path / "target.png"
    Image.new("L", (220, 32), color=255).save(context)
    Image.new("L", (220, 32), color=255).save(target)
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(
        [
            {
                "id": 7,
                "language": "English",
                "max_width": 220,
                "context_path": str(context),
                "target_path": str(target),
            }
        ]
    ).to_csv(manifest, index=False)

    target_dataset = RenderedTargetDataset(manifest)
    pair_dataset = RenderedPairDataset(manifest)

    target_item = target_dataset[0]
    pair_item = pair_dataset[0]

    assert target_item["id"] == "7"
    assert target_item["target"].shape[-2:] == (32, 384)
    assert pair_item["id"] == "7"
    assert pair_item["context"].shape[-2:] == (32, 1024)
    assert pair_item["target"].shape[-2:] == (32, 384)
