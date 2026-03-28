from __future__ import annotations

import torch
import torch.nn.functional as F


def compute_tokenizer_loss(
    recon: torch.Tensor, target: torch.Tensor, q_loss: torch.Tensor
) -> torch.Tensor:
    recon_l1 = F.l1_loss(recon, target)
    recon_bce = F.binary_cross_entropy(recon.clamp(1e-6, 1 - 1e-6), target)
    return recon_l1 + recon_bce + 0.25 * q_loss
