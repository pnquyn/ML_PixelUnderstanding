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
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--val-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--resume", default="")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--device", default="cuda")
    return parser


def select_tokenizer_sample_rows(dataset, model, sample_ids, device):
    rows = []
    model.eval()
    with torch.no_grad():
        for sample_id in sample_ids:
            item = next(sample for sample in dataset if str(sample["id"]) == str(sample_id))
            target = item["target"].unsqueeze(0).to(device)
            recon, _, _ = model(target)
            rows.append(
                {
                    "left": target[0].cpu(),
                    "middle": recon[0].cpu(),
                    "right": target[0].cpu(),
                }
            )
    return rows


def train_one_tokenizer_epoch(model, loader, optimizer, scaler, device):
    model.train()
    total = torch.tensor(0.0, device=device)
    for batch in loader:
        target = batch["target"].to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
            recon, _, q_loss = model(target)
            loss = compute_tokenizer_loss(recon, target, q_loss)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += loss.detach()
    return total / max(1, len(loader))


if __name__ == "__main__":
    args = build_tokenizer_argparser().parse_args()
    print(args)
