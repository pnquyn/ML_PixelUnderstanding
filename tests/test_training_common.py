from pathlib import Path

import pandas as pd
import torch
from PIL import Image

from ocrfree.data.datasets import RenderedPairDataset, RenderedTargetDataset
from ocrfree.training.common import (
    load_checkpoint_state,
    load_sample_ids,
    save_checkpoint_state,
    save_sample_ids,
)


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


def test_checkpoint_roundtrip_keeps_train_and_val_sample_ids(tmp_path: Path) -> None:
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=False)

    checkpoint_path = tmp_path / "last.pt"
    train_ids_path = tmp_path / "train_sample_ids.json"
    val_ids_path = tmp_path / "val_sample_ids.json"

    save_sample_ids(train_ids_path, ["1", "2", "3", "4"])
    save_sample_ids(val_ids_path, ["5", "6", "7", "8"])
    save_checkpoint_state(
        checkpoint_path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        scaler=scaler,
        epoch=4,
        best_metric=0.25,
        config={"batch_size": 8},
        train_sample_ids=["1", "2", "3", "4"],
        val_sample_ids=["5", "6", "7", "8"],
        extra={"latent_shape": (4, 48), "codebook_size": 512, "code_dim": 64},
    )
    state = load_checkpoint_state(checkpoint_path, map_location="cpu")

    assert checkpoint_path.exists()
    assert train_ids_path.exists()
    assert val_ids_path.exists()
    assert load_sample_ids(train_ids_path) == ["1", "2", "3", "4"]
    assert load_sample_ids(val_ids_path) == ["5", "6", "7", "8"]
    assert state["epoch"] == 4
    assert state["best_metric"] == 0.25
    assert state["train_sample_ids"] == ["1", "2", "3", "4"]
    assert state["val_sample_ids"] == ["5", "6", "7", "8"]
    assert state["latent_shape"] == (4, 48)
