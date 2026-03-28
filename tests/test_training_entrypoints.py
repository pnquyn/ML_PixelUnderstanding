from pathlib import Path

import torch

from ocrfree.models.vqvae import VQVAE
from ocrfree.training.tokenizer_trainer import (
    build_tokenizer_argparser,
    select_tokenizer_sample_rows,
)


def test_readme_documents_training_commands() -> None:
    readme = Path("README.md").read_text(encoding="utf-8")
    assert "## Training" in readme
    assert "## Inference" in readme


def test_tokenizer_argparser_and_sample_selection() -> None:
    parser = build_tokenizer_argparser()
    args = parser.parse_args(
        [
            "--train-manifest",
            "renders/train/manifest.csv",
            "--val-manifest",
            "renders/val/manifest.csv",
            "--output-dir",
            "checkpoints/tokenizer",
        ]
    )
    assert args.train_manifest.endswith("manifest.csv")
    assert args.val_manifest.endswith("manifest.csv")
    assert args.output_dir.endswith("tokenizer")

    dataset = [
        {"id": "1", "target": torch.zeros(1, 32, 384)},
        {"id": "2", "target": torch.ones(1, 32, 384)},
        {"id": "3", "target": torch.zeros(1, 32, 384)},
        {"id": "4", "target": torch.ones(1, 32, 384)},
    ]
    model = VQVAE(in_channels=1, hidden_dim=32, codebook_size=32, code_dim=16)
    rows = select_tokenizer_sample_rows(dataset, model, ["1", "2", "3", "4"], torch.device("cpu"))
    assert len(rows) == 4
    assert set(rows[0].keys()) == {"left", "middle", "right"}


def test_readme_documents_torchrun_commands() -> None:
    readme = Path("README.md").read_text(encoding="utf-8")
    assert "torchrun --nproc_per_node=2 -m ocrfree.training.tokenizer_trainer" in readme
    assert "torchrun --nproc_per_node=2 -m ocrfree.training.predictor_trainer" in readme
