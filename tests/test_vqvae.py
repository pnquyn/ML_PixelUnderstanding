import torch

from ocrfree.models.vqvae import VQVAE


def test_vqvae_reconstructs_target_shape() -> None:
    model = VQVAE(in_channels=1, hidden_dim=64, codebook_size=512, code_dim=64)
    batch = torch.randn(2, 1, 32, 384)
    recon, codes, loss = model(batch)
    assert recon.shape == batch.shape
    assert codes.ndim == 3
    assert loss.ndim == 0
