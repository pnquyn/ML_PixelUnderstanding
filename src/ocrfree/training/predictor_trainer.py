from __future__ import annotations

import argparse


def build_predictor_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--tokenizer-checkpoint", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--output-dir", default="checkpoints/predictor")
    return parser


if __name__ == "__main__":
    args = build_predictor_argparser().parse_args()
    print(args)
