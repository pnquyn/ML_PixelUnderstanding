from pathlib import Path

import pandas as pd
import torch
from PIL import Image

from ocrfree.data.datasets import RenderedPairDataset, RenderedTargetDataset
from ocrfree.training.common import load_checkpoint_state, save_checkpoint_state, save_sample_ids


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


def test_checkpoint_roundtrip_and_sample_ids(tmp_path: Path) -> None:
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scaler = torch.cuda.amp.GradScaler(enabled=False)

    checkpoint_path = tmp_path / "last.pt"
    sample_ids_path = tmp_path / "sample_ids.json"

    save_sample_ids(sample_ids_path, ["11", "22", "33", "44"])
    save_checkpoint_state(
        checkpoint_path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        scaler=scaler,
        epoch=3,
        best_metric=0.123,
        config={"batch_size": 8},
        sample_ids=["11", "22", "33", "44"],
    )
    state = load_checkpoint_state(checkpoint_path, map_location="cpu")

    assert checkpoint_path.exists()
    assert sample_ids_path.exists()
    assert state["epoch"] == 3
    assert state["best_metric"] == 0.123
    assert state["sample_ids"] == ["11", "22", "33", "44"]
