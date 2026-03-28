from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import ConcatDataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm.auto import tqdm

from ocrfree.data.datasets import RenderedTargetDataset
from ocrfree.data.preprocessing import build_target_augment
from ocrfree.data.rendering import render_split_dataset
from ocrfree.models.vqvae import VQVAE
from ocrfree.training.common import (
    distributed_barrier,
    format_metric_message,
    init_distributed,
    is_rank_zero,
    load_checkpoint_state,
    load_sample_ids,
    reduce_mean,
    save_checkpoint_state,
    save_sample_ids,
    setup_seed,
)
from ocrfree.training.sample_viz import save_epoch_collage, select_fixed_sample_ids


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
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--codebook-size", type=int, default=512)
    parser.add_argument("--code-dim", type=int, default=64)
    parser.add_argument("--synthetic-csv", default="")
    parser.add_argument("--synthetic-render-dir", default="renders/synthetic")
    parser.add_argument("--disable-synthetic", action="store_true")
    return parser


def select_tokenizer_sample_rows(dataset, model, sample_ids, device):
    rows = []
    model.eval()
    with torch.no_grad():
        for sample_id in sample_ids:
            if hasattr(dataset, "get_by_id"):
                item = dataset.get_by_id(sample_id)
            else:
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
    progress = tqdm(
        loader,
        desc="Tokenizer train",
        leave=False,
        disable=not is_rank_zero(),
    )
    for batch in progress:
        target = batch["target"].to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
            recon, _, q_loss = model(target)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            loss = compute_tokenizer_loss(
                recon.to(torch.float32),
                target.to(torch.float32),
                q_loss.to(torch.float32),
            )
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += loss.detach()
        if is_rank_zero():
            progress.set_postfix({"loss": f"{float(loss.detach().cpu()):.4f}"})
    return reduce_mean(total / max(1, len(loader)))


def _unwrap_model(model):
    return model.module if isinstance(model, DistributedDataParallel) else model


def _build_loader(dataset, batch_size: int, num_workers: int, shuffle: bool, distributed: bool):
    sampler = DistributedSampler(dataset, shuffle=shuffle) if distributed else None
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=num_workers,
    )
    return loader, sampler


def _prepare_synthetic_manifest(
    synthetic_csv: str | Path,
    synthetic_render_dir: str | Path,
) -> Path:
    synthetic_csv = Path(synthetic_csv)
    synthetic_render_dir = Path(synthetic_render_dir)
    manifest_path = synthetic_render_dir / "manifest.csv"
    if manifest_path.exists():
        return manifest_path
    render_split_dataset(
        csv_path=synthetic_csv,
        split_name=synthetic_render_dir.name,
        output_root=synthetic_render_dir.parent,
    )
    return manifest_path


def _resolve_sample_ids(output_dir: Path, filename: str, dataset, seed: int) -> list[str]:
    path = output_dir / filename
    if path.exists():
        return load_sample_ids(path)
    available_ids = [str(sample_id) for sample_id in dataset.frame["id"].tolist()]
    sample_ids = select_fixed_sample_ids(available_ids, count=min(4, len(available_ids)), seed=seed)
    if is_rank_zero():
        save_sample_ids(path, sample_ids)
    return sample_ids


@torch.no_grad()
def run_tokenizer_validation(
    model,
    manifest_path: str | Path,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    sample_ids: list[str],
):
    dataset = RenderedTargetDataset(Path(manifest_path))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    model.eval()

    total_recon = 0.0
    total_l1 = 0.0
    total_bce = 0.0
    total_q = 0.0
    batches = 0
    for batch in loader:
        target = batch["target"].to(device)
        recon, _, q_loss = model(target)
        recon_l1 = F.l1_loss(recon, target)
        recon_bce = F.binary_cross_entropy(recon.clamp(1e-6, 1 - 1e-6), target)
        recon_loss = recon_l1 + recon_bce + 0.25 * q_loss
        total_recon += float(recon_loss.detach().cpu())
        total_l1 += float(recon_l1.detach().cpu())
        total_bce += float(recon_bce.detach().cpu())
        total_q += float(q_loss.detach().cpu())
        batches += 1

    rows = select_tokenizer_sample_rows(dataset, model, sample_ids, device)
    denom = max(1, batches)
    return {
        "val_recon_loss": total_recon / denom,
        "val_l1": total_l1 / denom,
        "val_bce": total_bce / denom,
        "val_q_loss": total_q / denom,
        "rows": rows,
    }


def run_tokenizer_training(
    train_manifest: str | Path,
    val_manifest: str | Path,
    output_dir: str | Path,
    epochs: int,
    batch_size: int,
    lr: float,
    num_workers: int,
    save_every: int,
    resume: str,
    seed: int,
    device: str,
    hidden_dim: int,
    codebook_size: int,
    code_dim: int,
    synthetic_csv: str | Path = "",
    synthetic_render_dir: str | Path = "renders/synthetic",
    disable_synthetic: bool = False,
):
    setup_seed(seed)
    output_dir = Path(output_dir)
    device_obj, distributed = init_distributed(device)
    target_augment = build_target_augment()
    base_train_dataset = RenderedTargetDataset(Path(train_manifest), target_augment=target_augment)
    val_dataset = RenderedTargetDataset(Path(val_manifest))
    train_dataset = base_train_dataset
    if synthetic_csv and not disable_synthetic:
        synthetic_manifest = _prepare_synthetic_manifest(synthetic_csv, synthetic_render_dir)
        synthetic_dataset = RenderedTargetDataset(synthetic_manifest, target_augment=target_augment)
        train_dataset = ConcatDataset([base_train_dataset, synthetic_dataset])
    train_loader, train_sampler = _build_loader(
        train_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
        distributed=distributed,
    )

    model = VQVAE(
        in_channels=1,
        hidden_dim=hidden_dim,
        codebook_size=codebook_size,
        code_dim=code_dim,
    ).to(device_obj)
    if distributed:
        ddp_device_ids = [device_obj.index] if device_obj.type == "cuda" else None
        model = DistributedDataParallel(model, device_ids=ddp_device_ids)

    optimizer = torch.optim.Adam(_unwrap_model(model).parameters(), lr=lr)
    scaler = torch.amp.GradScaler(device_obj.type, enabled=device_obj.type == "cuda")
    start_epoch = 1
    best_metric = float("inf")

    train_sample_ids = _resolve_sample_ids(output_dir, "train_sample_ids.json", base_train_dataset, seed)
    val_sample_ids = _resolve_sample_ids(output_dir, "val_sample_ids.json", val_dataset, seed + 1)

    if resume:
        resume_path = Path(resume)
        if resume_path.exists():
            state = load_checkpoint_state(resume_path, map_location=device_obj)
            _unwrap_model(model).load_state_dict(state["model_state"])
            optimizer.load_state_dict(state["optimizer_state"])
            scaler.load_state_dict(state["scaler_state"])
            start_epoch = int(state["epoch"]) + 1
            best_metric = float(state["best_metric"])
            train_sample_ids = list(state.get("train_sample_ids", train_sample_ids))
            val_sample_ids = list(state.get("val_sample_ids", val_sample_ids))
            if is_rank_zero():
                save_sample_ids(output_dir / "train_sample_ids.json", train_sample_ids)
                save_sample_ids(output_dir / "val_sample_ids.json", val_sample_ids)

    metrics: dict[str, float] = {}
    epoch_progress = tqdm(
        range(start_epoch, epochs + 1),
        desc="Tokenizer epochs",
        disable=not is_rank_zero(),
    )
    for epoch in epoch_progress:
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        train_loss = train_one_tokenizer_epoch(model, train_loader, optimizer, scaler, device_obj)
        metrics = {"train_loss": float(train_loss.detach().cpu())}

        if is_rank_zero():
            unwrapped = _unwrap_model(model)
            validation = run_tokenizer_validation(
                model=unwrapped,
                manifest_path=val_manifest,
                batch_size=batch_size,
                num_workers=num_workers,
                device=device_obj,
                sample_ids=val_sample_ids,
            )
            train_rows = select_tokenizer_sample_rows(
                base_train_dataset,
                unwrapped,
                train_sample_ids,
                device_obj,
            )
            save_epoch_collage(train_rows, output_dir / "train_samples" / f"epoch_{epoch:03d}.png")
            save_epoch_collage(
                validation["rows"], output_dir / "val_samples" / f"epoch_{epoch:03d}.png"
            )

            checkpoint_extra = {
                "latent_shape": unwrapped.latent_shape,
                "codebook_size": unwrapped.quantizer.codebook_size,
                "code_dim": unwrapped.quantizer.code_dim,
            }
            checkpoint_config = {
                "train_manifest": str(train_manifest),
                "val_manifest": str(val_manifest),
                "epochs": epochs,
                "batch_size": batch_size,
                "lr": lr,
                "num_workers": num_workers,
                "save_every": save_every,
                "seed": seed,
                "device": device,
                "hidden_dim": hidden_dim,
                "codebook_size": codebook_size,
                "code_dim": code_dim,
                "synthetic_csv": str(synthetic_csv) if synthetic_csv else "",
                "synthetic_render_dir": str(synthetic_render_dir),
                "disable_synthetic": disable_synthetic,
            }
            if float(validation["val_recon_loss"]) <= best_metric:
                best_metric = float(validation["val_recon_loss"])
                save_checkpoint_state(
                    checkpoint_path=output_dir / "best.pt",
                    model=unwrapped,
                    optimizer=optimizer,
                    scaler=scaler,
                    epoch=epoch,
                    best_metric=best_metric,
                    config=checkpoint_config,
                    train_sample_ids=train_sample_ids,
                    val_sample_ids=val_sample_ids,
                    extra=checkpoint_extra,
                )
            save_checkpoint_state(
                checkpoint_path=output_dir / "last.pt",
                model=unwrapped,
                optimizer=optimizer,
                scaler=scaler,
                epoch=epoch,
                best_metric=best_metric,
                config=checkpoint_config,
                train_sample_ids=train_sample_ids,
                val_sample_ids=val_sample_ids,
                extra=checkpoint_extra,
            )
            if epoch % save_every == 0:
                save_checkpoint_state(
                    checkpoint_path=output_dir / f"epoch_{epoch:03d}.pt",
                    model=unwrapped,
                    optimizer=optimizer,
                    scaler=scaler,
                    epoch=epoch,
                    best_metric=best_metric,
                    config=checkpoint_config,
                    train_sample_ids=train_sample_ids,
                    val_sample_ids=val_sample_ids,
                    extra=checkpoint_extra,
                )
            metrics.update({key: float(value) for key, value in validation.items() if key != "rows"})
            summary = format_metric_message(
                f"[Tokenizer][Epoch {epoch}/{epochs}]",
                metrics,
                ["train_loss", "val_recon_loss", "val_l1", "val_bce", "val_q_loss"],
            )
            tqdm.write(summary)
            epoch_progress.set_postfix(
                {
                    "train": f"{metrics['train_loss']:.4f}",
                    "val": f"{metrics['val_recon_loss']:.4f}",
                }
            )
        if distributed:
            distributed_barrier(device_obj)

    return metrics


if __name__ == "__main__":
    args = build_tokenizer_argparser().parse_args()
    run_tokenizer_training(
        train_manifest=args.train_manifest,
        val_manifest=args.val_manifest,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        num_workers=args.num_workers,
        save_every=args.save_every,
        resume=args.resume,
        seed=args.seed,
        device=args.device,
        hidden_dim=args.hidden_dim,
        codebook_size=args.codebook_size,
        code_dim=args.code_dim,
        synthetic_csv=args.synthetic_csv,
        synthetic_render_dir=args.synthetic_render_dir,
        disable_synthetic=args.disable_synthetic,
    )
