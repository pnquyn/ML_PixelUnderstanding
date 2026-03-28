from pathlib import Path

import torch
from PIL import Image

from ocrfree.infer import greedy_decode_tokens, save_predicted_image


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
    assert torch.all(tokens[:, 1:] == 3)


def test_save_predicted_image_writes_png(tmp_path: Path) -> None:
    output = tmp_path / "predicted.png"
    image_tensor = torch.ones(1, 32, 384)
    save_predicted_image(image_tensor, output)
    saved = Image.open(output)
    assert output.exists()
    assert saved.size == (384, 32)
