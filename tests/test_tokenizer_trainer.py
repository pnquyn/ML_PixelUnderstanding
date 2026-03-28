import torch

from ocrfree.models.vqvae import VQVAE
from ocrfree.training.tokenizer_trainer import compute_tokenizer_loss


def test_compute_tokenizer_loss_returns_scalar() -> None:
    model = VQVAE(in_channels=1, hidden_dim=64, codebook_size=512, code_dim=64)
    batch = torch.rand(2, 1, 32, 384)
    recon, _, q_loss = model(batch)
    loss = compute_tokenizer_loss(recon, batch, q_loss)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
