from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class VectorQuantizer(nn.Module):
    def __init__(self, codebook_size: int, code_dim: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(codebook_size, code_dim)
        self.code_dim = code_dim
        self.codebook_size = codebook_size
        self.embedding.weight.data.uniform_(-1.0 / codebook_size, 1.0 / codebook_size)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, height, width, channels = x.shape
        flat = x.reshape(-1, channels)
        distances = (
            flat.pow(2).sum(dim=1, keepdim=True)
            - 2 * flat @ self.embedding.weight.t()
            + self.embedding.weight.pow(2).sum(dim=1)
        )
        indices = distances.argmin(dim=1)
        quantized = self.embedding(indices).view(batch, height, width, channels)
        commit_loss = F.mse_loss(quantized.detach(), x) + F.mse_loss(quantized, x.detach())
        quantized = x + (quantized - x).detach()
        return quantized, indices.view(batch, height, width), commit_loss


class VQVAE(nn.Module):
    def __init__(self, in_channels: int, hidden_dim: int, codebook_size: int, code_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, code_dim, kernel_size=4, stride=2, padding=1),
        )
        self.quantizer = VectorQuantizer(codebook_size, code_dim)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(code_dim, hidden_dim, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(hidden_dim, hidden_dim, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(hidden_dim, in_channels, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        latent = self.encoder(x)
        latent = latent.permute(0, 2, 3, 1).contiguous()
        quantized, codes, q_loss = self.quantizer(latent)
        quantized = quantized.permute(0, 3, 1, 2).contiguous()
        return quantized, codes, q_loss

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    @property
    def latent_shape(self) -> tuple[int, int]:
        return (4, 48)

    def codes_to_quantized(self, codes: torch.Tensor) -> torch.Tensor:
        quantized = self.quantizer.embedding(codes).permute(0, 3, 1, 2).contiguous()
        return quantized

    def decode_codes(self, codes: torch.Tensor) -> torch.Tensor:
        return self.decode(self.codes_to_quantized(codes))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        quantized, codes, q_loss = self.encode(x)
        reconstruction = self.decode(quantized)
        return reconstruction, codes, q_loss
