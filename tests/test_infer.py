from pathlib import Path

import pandas as pd
import torch
from PIL import Image

from ocrfree.infer import (
    greedy_decode_tokens,
    run_manifest_inference,
    run_single_image_inference,
    save_predicted_image,
)
from ocrfree.models.predictor import ContextToTokenPredictor
from ocrfree.models.vqvae import VQVAE
from ocrfree.training.common import save_checkpoint_state


class DummyModel:
    def __call__(self, context: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        batch, seq = tokens.shape
        vocab = 8
        logits = torch.zeros(batch, seq, vocab)
        logits[:, :, 3] = 1.0
        return logits


def test_greedy_decode_tokens_returns_fixed_length_sequence() -> None:
    model = DummyModel()
    context = torch.zeros(1, 1, 32, 1024)
    tokens = greedy_decode_tokens(model=model, context=context, bos_token=0, steps=6)
    assert tokens.shape == (1, 6)
    assert torch.all(tokens == 3)


def test_save_predicted_image_writes_png(tmp_path: Path) -> None:
    output = tmp_path / "predicted.png"
    image_tensor = torch.ones(1, 32, 384)
    save_predicted_image(image_tensor, output)
    saved = Image.open(output)
    assert output.exists()
    assert saved.size == (384, 32)


def _write_checkpoints(tmp_path: Path) -> tuple[Path, Path]:
    tokenizer = VQVAE(in_channels=1, hidden_dim=16, codebook_size=32, code_dim=8)
    predictor = ContextToTokenPredictor(
        codebook_size=32,
        max_target_tokens=192,
        d_model=32,
        num_encoder_layers=1,
        num_decoder_layers=1,
        num_heads=4,
    )
    tokenizer_optimizer = torch.optim.Adam(tokenizer.parameters(), lr=1e-3)
    predictor_optimizer = torch.optim.Adam(predictor.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cpu", enabled=False)

    tokenizer_checkpoint = tmp_path / "tokenizer.pt"
    predictor_checkpoint = tmp_path / "predictor.pt"
    save_checkpoint_state(
        checkpoint_path=tokenizer_checkpoint,
        model=tokenizer,
        optimizer=tokenizer_optimizer,
        scaler=scaler,
        epoch=1,
        best_metric=0.1,
        config={"hidden_dim": 16, "codebook_size": 32, "code_dim": 8},
        train_sample_ids=["1", "2", "3", "4"],
        val_sample_ids=["1", "2", "3", "4"],
        extra={"latent_shape": (4, 48), "codebook_size": 32, "code_dim": 8},
    )
    save_checkpoint_state(
        checkpoint_path=predictor_checkpoint,
        model=predictor,
        optimizer=predictor_optimizer,
        scaler=scaler,
        epoch=1,
        best_metric=0.1,
        config={
            "d_model": 32,
            "num_encoder_layers": 1,
            "num_decoder_layers": 1,
            "num_heads": 4,
        },
        train_sample_ids=["1", "2", "3", "4"],
        val_sample_ids=["1", "2", "3", "4"],
        extra={
            "latent_shape": (4, 48),
            "max_target_tokens": 192,
            "bos_token_id": 32,
            "codebook_size": 32,
            "d_model": 32,
            "num_encoder_layers": 1,
            "num_decoder_layers": 1,
            "num_heads": 4,
        },
    )
    return predictor_checkpoint, tokenizer_checkpoint


def test_run_single_image_inference_writes_output(tmp_path: Path) -> None:
    predictor_checkpoint, tokenizer_checkpoint = _write_checkpoints(tmp_path)
    context_path = tmp_path / "context.png"
    Image.new("L", (220, 32), color=255).save(context_path)
    output_path = tmp_path / "predicted.png"

    run_single_image_inference(
        input_path=context_path,
        output_path=output_path,
        predictor_checkpoint=predictor_checkpoint,
        tokenizer_checkpoint=tokenizer_checkpoint,
        steps=192,
        device="cpu",
    )

    image = Image.open(output_path)
    assert output_path.exists()
    assert image.size == (384, 32)


def test_run_manifest_inference_writes_stable_output_names(tmp_path: Path) -> None:
    predictor_checkpoint, tokenizer_checkpoint = _write_checkpoints(tmp_path)
    context_path = tmp_path / "context.png"
    Image.new("L", (220, 32), color=255).save(context_path)
    manifest_path = tmp_path / "manifest.csv"
    pd.DataFrame(
        [
            {"id": 7, "context_path": str(context_path)},
            {"id": 8, "context_path": str(context_path)},
        ]
    ).to_csv(manifest_path, index=False)
    output_dir = tmp_path / "predictions"

    run_manifest_inference(
        manifest_path=manifest_path,
        output_dir=output_dir,
        predictor_checkpoint=predictor_checkpoint,
        tokenizer_checkpoint=tokenizer_checkpoint,
        steps=192,
        device="cpu",
    )

    assert (output_dir / "7.png").exists()
    assert (output_dir / "8.png").exists()
