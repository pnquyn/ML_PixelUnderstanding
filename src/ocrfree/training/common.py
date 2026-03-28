from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist


def setup_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    return dist.get_rank() if is_distributed() else 0


def is_rank_zero() -> bool:
    return get_rank() == 0


def init_distributed(device: str) -> tuple[torch.device, bool]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size == 1:
        return torch.device(device), False
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    return torch.device(f"cuda:{local_rank}"), True


def reduce_mean(value: torch.Tensor) -> torch.Tensor:
    if not is_distributed():
        return value
    reduced = value.clone()
    dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
    reduced /= dist.get_world_size()
    return reduced


def distributed_barrier(device: torch.device) -> None:
    if not is_distributed():
        return
    if device.type == "cuda" and device.index is not None:
        dist.barrier(device_ids=[device.index])
        return
    dist.barrier()


def format_metric_message(label: str, metrics: dict[str, float], order: list[str]) -> str:
    parts = [label]
    for key in order:
        if key in metrics:
            parts.append(f"{key}={metrics[key]:.4f}")
    return " | ".join(parts)


def save_sample_ids(path: Path, sample_ids: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sample_ids, indent=2), encoding="utf-8")


def load_sample_ids(path: Path) -> list[str]:
    return json.loads(path.read_text(encoding="utf-8"))


def save_checkpoint_state(
    checkpoint_path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    epoch: int,
    best_metric: float,
    config: dict[str, Any],
    train_sample_ids: list[str],
    val_sample_ids: list[str],
    extra: dict[str, Any] | None = None,
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict(),
        "best_metric": best_metric,
        "config": config,
        "train_sample_ids": train_sample_ids,
        "val_sample_ids": val_sample_ids,
    }
    if extra:
        payload.update(extra)
    torch.save(payload, checkpoint_path)


def load_checkpoint_state(
    checkpoint_path: Path, map_location: str | torch.device
) -> dict[str, Any]:
    return torch.load(checkpoint_path, map_location=map_location)
