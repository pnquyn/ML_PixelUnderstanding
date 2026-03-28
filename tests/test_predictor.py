import torch

from ocrfree.models.predictor import ContextToTokenPredictor
from ocrfree.training.predictor_trainer import build_predictor_argparser, flatten_code_grid


def test_predictor_outputs_logits_for_image_tokens() -> None:
    model = ContextToTokenPredictor(
        codebook_size=512,
        max_target_tokens=48,
        d_model=128,
        num_encoder_layers=2,
        num_decoder_layers=2,
        num_heads=4,
    )
    context = torch.randn(2, 1, 32, 1024)
    target_tokens = torch.randint(0, 512, (2, 48))
    logits = model(context, target_tokens)
    assert logits.shape == (2, 48, 512)


def test_predictor_argparser_and_flatten_code_grid() -> None:
    parser = build_predictor_argparser()
    args = parser.parse_args(
        [
            "--train-manifest",
            "renders/train/manifest.csv",
            "--val-manifest",
            "renders/val/manifest.csv",
            "--tokenizer-checkpoint",
            "checkpoints/tokenizer/best.pt",
            "--output-dir",
            "checkpoints/predictor",
        ]
    )
    assert args.tokenizer_checkpoint.endswith("best.pt")
    codes = torch.randint(0, 32, (2, 4, 48))
    flat = flatten_code_grid(codes)
    assert flat.shape == (2, 192)
