import torch

from ocrfree.infer import greedy_decode_tokens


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
