import torch

from ocrfree.models.predictor import ContextToTokenPredictor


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
