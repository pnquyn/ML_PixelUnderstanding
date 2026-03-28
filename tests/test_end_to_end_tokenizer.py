from pathlib import Path

import pandas as pd
import torch
from PIL import Image

from ocrfree.models.vqvae import VQVAE
from ocrfree.training.common import load_checkpoint_state, load_sample_ids
from ocrfree.training.tokenizer_trainer import run_tokenizer_training, run_tokenizer_validation


def _write_manifest(manifest_path: Path, image_path: Path, count: int) -> None:
    rows = []
    for index in range(count):
        rows.append(
            {
                "id": index + 1,
                "language": "English",
                "max_width": 220,
                "context_path": str(image_path),
                "target_path": str(image_path),
            }
        )
    pd.DataFrame(rows).to_csv(manifest_path, index=False)


def test_run_tokenizer_validation_returns_metrics_and_rows(tmp_path: Path) -> None:
    target_path = tmp_path / "target.png"
    Image.new("L", (220, 32), color=255).save(target_path)
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(
        [
            {
                "id": 1,
                "language": "English",
                "max_width": 220,
                "context_path": str(target_path),
                "target_path": str(target_path),
            }
        ]
    ).to_csv(manifest, index=False)

    model = VQVAE(in_channels=1, hidden_dim=16, codebook_size=32, code_dim=8)
    metrics = run_tokenizer_validation(
        model=model,
        manifest_path=manifest,
        batch_size=1,
        num_workers=0,
        device=torch.device("cpu"),
        sample_ids=["1", "1", "1", "1"],
    )
    assert "val_recon_loss" in metrics
    assert "rows" in metrics
    assert len(metrics["rows"]) == 4


def test_run_tokenizer_training_writes_checkpoints_and_samples(tmp_path: Path) -> None:
    target_path = tmp_path / "target.png"
    Image.new("L", (220, 32), color=255).save(target_path)
    train_manifest = tmp_path / "train_manifest.csv"
    val_manifest = tmp_path / "val_manifest.csv"
    _write_manifest(train_manifest, target_path, count=4)
    _write_manifest(val_manifest, target_path, count=4)

    output_dir = tmp_path / "checkpoints" / "tokenizer"
    run_tokenizer_training(
        train_manifest=train_manifest,
        val_manifest=val_manifest,
        output_dir=output_dir,
        epochs=1,
        batch_size=2,
        lr=1e-3,
        num_workers=0,
        save_every=1,
        resume="",
        seed=13,
        device="cpu",
        hidden_dim=16,
        codebook_size=32,
        code_dim=8,
    )

    assert (output_dir / "best.pt").exists()
    assert (output_dir / "last.pt").exists()
    assert (output_dir / "epoch_001.pt").exists()
    assert (output_dir / "train_samples" / "epoch_001.png").exists()
    assert (output_dir / "val_samples" / "epoch_001.png").exists()
    assert load_sample_ids(output_dir / "train_sample_ids.json")
    assert load_sample_ids(output_dir / "val_sample_ids.json")

    state = load_checkpoint_state(output_dir / "best.pt", map_location="cpu")
    assert state["latent_shape"] == (4, 48)
    assert state["train_sample_ids"]
    assert state["val_sample_ids"]


def test_run_tokenizer_training_renders_and_uses_synthetic_csv(tmp_path: Path) -> None:
    target_path = tmp_path / "target.png"
    Image.new("L", (220, 32), color=255).save(target_path)
    train_manifest = tmp_path / "train_manifest.csv"
    val_manifest = tmp_path / "val_manifest.csv"
    _write_manifest(train_manifest, target_path, count=4)
    _write_manifest(val_manifest, target_path, count=4)

    synthetic_csv = tmp_path / "synthetic_train.csv"
    pd.DataFrame(
        [
            {
                "id": "syn_1",
                "language": "English",
                "context": "hello there general",
                "target": "kenobi",
                "max_width": 320,
            }
        ]
    ).to_csv(synthetic_csv, index=False)

    synthetic_render_dir = tmp_path / "renders" / "synthetic"
    output_dir = tmp_path / "checkpoints" / "tokenizer_synth"
    run_tokenizer_training(
        train_manifest=train_manifest,
        val_manifest=val_manifest,
        output_dir=output_dir,
        epochs=1,
        batch_size=2,
        lr=1e-3,
        num_workers=0,
        save_every=1,
        resume="",
        seed=13,
        device="cpu",
        hidden_dim=16,
        codebook_size=32,
        code_dim=8,
        synthetic_csv=synthetic_csv,
        synthetic_render_dir=synthetic_render_dir,
        disable_synthetic=False,
    )

    assert (synthetic_render_dir / "manifest.csv").exists()
    synthetic_manifest = pd.read_csv(synthetic_render_dir / "manifest.csv")
    assert len(synthetic_manifest) == 1
    assert (output_dir / "best.pt").exists()
