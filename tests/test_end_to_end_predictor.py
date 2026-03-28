from pathlib import Path

import pandas as pd
import torch
from PIL import Image

from ocrfree.models.predictor import ContextToTokenPredictor
from ocrfree.models.vqvae import VQVAE
from ocrfree.training.common import load_checkpoint_state, load_sample_ids, save_checkpoint_state
from ocrfree.training.predictor_trainer import run_predictor_training, run_predictor_validation


def _write_manifest(manifest_path: Path, context_path: Path, target_path: Path, count: int) -> None:
    rows = []
    for index in range(count):
        rows.append(
            {
                "id": index + 1,
                "language": "English",
                "max_width": 220,
                "context_path": str(context_path),
                "target_path": str(target_path),
            }
        )
    pd.DataFrame(rows).to_csv(manifest_path, index=False)


def _write_tokenizer_checkpoint(checkpoint_path: Path) -> None:
    model = VQVAE(in_channels=1, hidden_dim=16, codebook_size=32, code_dim=8)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    save_checkpoint_state(
        checkpoint_path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        scaler=scaler,
        epoch=1,
        best_metric=0.1,
        config={"hidden_dim": 16, "codebook_size": 32, "code_dim": 8},
        train_sample_ids=["1", "2", "3", "4"],
        val_sample_ids=["1", "2", "3", "4"],
        extra={"latent_shape": (4, 48), "codebook_size": 32, "code_dim": 8},
    )


def test_run_predictor_validation_returns_metrics_and_rows(tmp_path: Path) -> None:
    context_path = tmp_path / "context.png"
    target_path = tmp_path / "target.png"
    Image.new("L", (220, 32), color=255).save(context_path)
    Image.new("L", (220, 32), color=255).save(target_path)
    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, context_path, target_path, count=1)

    tokenizer = VQVAE(in_channels=1, hidden_dim=16, codebook_size=32, code_dim=8)
    predictor = ContextToTokenPredictor(
        codebook_size=32,
        max_target_tokens=192,
        d_model=32,
        num_encoder_layers=1,
        num_decoder_layers=1,
        num_heads=4,
    )
    metrics = run_predictor_validation(
        model=predictor,
        tokenizer=tokenizer,
        manifest_path=manifest,
        batch_size=1,
        num_workers=0,
        device=torch.device("cpu"),
        sample_ids=["1", "1", "1", "1"],
        bos_token_id=32,
        latent_shape=(4, 48),
    )
    assert "val_total_loss" in metrics
    assert "rows" in metrics
    assert len(metrics["rows"]) == 4


def test_run_predictor_training_writes_checkpoints_and_samples(tmp_path: Path) -> None:
    context_path = tmp_path / "context.png"
    target_path = tmp_path / "target.png"
    Image.new("L", (220, 32), color=255).save(context_path)
    Image.new("L", (220, 32), color=255).save(target_path)

    train_manifest = tmp_path / "train_manifest.csv"
    val_manifest = tmp_path / "val_manifest.csv"
    _write_manifest(train_manifest, context_path, target_path, count=4)
    _write_manifest(val_manifest, context_path, target_path, count=4)

    tokenizer_checkpoint = tmp_path / "tokenizer_best.pt"
    _write_tokenizer_checkpoint(tokenizer_checkpoint)

    output_dir = tmp_path / "checkpoints" / "predictor"
    run_predictor_training(
        train_manifest=train_manifest,
        val_manifest=val_manifest,
        tokenizer_checkpoint=tokenizer_checkpoint,
        output_dir=output_dir,
        epochs=1,
        batch_size=2,
        lr=1e-3,
        num_workers=0,
        save_every=1,
        resume="",
        seed=13,
        device="cpu",
        d_model=32,
        num_encoder_layers=1,
        num_decoder_layers=1,
        num_heads=4,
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
    assert state["max_target_tokens"] == 192
    assert state["bos_token_id"] == 32


def test_run_predictor_training_renders_and_uses_synthetic_csv(tmp_path: Path) -> None:
    context_path = tmp_path / "context.png"
    target_path = tmp_path / "target.png"
    Image.new("L", (220, 32), color=255).save(context_path)
    Image.new("L", (220, 32), color=255).save(target_path)

    train_manifest = tmp_path / "train_manifest.csv"
    val_manifest = tmp_path / "val_manifest.csv"
    _write_manifest(train_manifest, context_path, target_path, count=4)
    _write_manifest(val_manifest, context_path, target_path, count=4)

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

    tokenizer_checkpoint = tmp_path / "tokenizer_best.pt"
    _write_tokenizer_checkpoint(tokenizer_checkpoint)

    synthetic_render_dir = tmp_path / "renders" / "synthetic"
    output_dir = tmp_path / "checkpoints" / "predictor_synth"
    run_predictor_training(
        train_manifest=train_manifest,
        val_manifest=val_manifest,
        tokenizer_checkpoint=tokenizer_checkpoint,
        output_dir=output_dir,
        epochs=1,
        batch_size=2,
        lr=1e-3,
        num_workers=0,
        save_every=1,
        resume="",
        seed=13,
        device="cpu",
        d_model=32,
        num_encoder_layers=1,
        num_decoder_layers=1,
        num_heads=4,
        synthetic_csv=synthetic_csv,
        synthetic_render_dir=synthetic_render_dir,
        disable_synthetic=False,
    )

    assert (synthetic_render_dir / "manifest.csv").exists()
    synthetic_manifest = pd.read_csv(synthetic_render_dir / "manifest.csv")
    assert len(synthetic_manifest) == 1
    assert (output_dir / "best.pt").exists()
