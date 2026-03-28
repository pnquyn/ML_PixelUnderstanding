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


def train_one_predictor_epoch(model, tokenizer, loader, optimizer, scaler, device):
    model.train()
    tokenizer.eval()
    total = torch.tensor(0.0, device=device)
    for batch in loader:
        context = batch["context"].to(device)
        target = batch["target"].to(device)
        with torch.no_grad():
            _, codes, _ = tokenizer(target)
            target_tokens = flatten_code_grid(codes)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
            logits = model(context, target_tokens)
            loss = torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)),
                target_tokens.view(-1),
            )
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += loss.detach()
    return total / max(1, len(loader))


if __name__ == "__main__":
    args = build_predictor_argparser().parse_args()
    print(args)
