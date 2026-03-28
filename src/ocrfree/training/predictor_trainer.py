from __future__ import annotations

import argparse

import torch


def build_predictor_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--val-manifest", required=True)
    parser.add_argument("--tokenizer-checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--resume", default="")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--device", default="cuda")
    return parser


def flatten_code_grid(codes: torch.Tensor) -> torch.Tensor:
    return codes.view(codes.size(0), -1)


def unflatten_code_grid(tokens: torch.Tensor, latent_shape: tuple[int, int]) -> torch.Tensor:
    return tokens.view(tokens.size(0), latent_shape[0], latent_shape[1])


if __name__ == "__main__":
    args = build_predictor_argparser().parse_args()
    print(args)
