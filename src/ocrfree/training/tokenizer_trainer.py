from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F


def compute_tokenizer_loss(
    recon: torch.Tensor, target: torch.Tensor, q_loss: torch.Tensor
) -> torch.Tensor:
    recon_l1 = F.l1_loss(recon, target)
    recon_bce = F.binary_cross_entropy(recon.clamp(1e-6, 1 - 1e-6), target)
    return recon_l1 + recon_bce + 0.25 * q_loss


def build_tokenizer_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--output-dir", default="checkpoints/tokenizer")
    return parser


if __name__ == "__main__":
    args = build_tokenizer_argparser().parse_args()
    print(args)
