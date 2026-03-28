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

from ocrfree.data.datasets import RenderedPairDataset
from ocrfree.data.preprocessing import build_context_augment, build_target_augment
from ocrfree.data.rendering import render_split_dataset
from ocrfree.models.predictor import ContextToTokenPredictor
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
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--num-encoder-layers", type=int, default=4)
    parser.add_argument("--num-decoder-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--synthetic-csv", default="")
    parser.add_argument("--synthetic-render-dir", default="renders/synthetic")
    parser.add_argument("--disable-synthetic", action="store_true")
    return parser


def flatten_code_grid(codes: torch.Tensor) -> torch.Tensor:
    return codes.view(codes.size(0), -1)


def unflatten_code_grid(tokens: torch.Tensor, latent_shape: tuple[int, int]) -> torch.Tensor:
    return tokens.view(tokens.size(0), latent_shape[0], latent_shape[1])


def prepend_bos_token(target_tokens: torch.Tensor, bos_token_id: int) -> torch.Tensor:
    bos = torch.full(
        (target_tokens.size(0), 1),
        bos_token_id,
        dtype=target_tokens.dtype,
        device=target_tokens.device,
    )
    if target_tokens.size(1) == 1:
        return bos
    return torch.cat([bos, target_tokens[:, :-1]], dim=1)


@torch.no_grad()
def greedy_decode_image_tokens(
    model,
    context: torch.Tensor,
    bos_token_id: int,
    max_target_tokens: int,
) -> torch.Tensor:
    decoder_tokens = torch.full(
        (context.size(0), 1),
        bos_token_id,
        dtype=torch.long,
        device=context.device,
    )
    predictions: list[torch.Tensor] = []
    for _ in range(max_target_tokens):
        logits = model(context, decoder_tokens)
        next_token = logits[:, -1].argmax(dim=-1, keepdim=True)
        predictions.append(next_token)
        if len(predictions) < max_target_tokens:
            decoder_tokens = torch.cat([decoder_tokens, next_token], dim=1)
    return torch.cat(predictions, dim=1)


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


def _resolve_sample_ids(output_dir: Path, filename: str, dataset, seed: int) -> list[str]:
    path = output_dir / filename
    if path.exists():
        return load_sample_ids(path)
    available_ids = [str(sample_id) for sample_id in dataset.frame["id"].tolist()]
    sample_ids = select_fixed_sample_ids(available_ids, count=min(4, len(available_ids)), seed=seed)
    if is_rank_zero():
        save_sample_ids(path, sample_ids)
    return sample_ids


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


def load_tokenizer_from_checkpoint(
    checkpoint_path: str | Path, device: torch.device
) -> tuple[VQVAE, dict]:
    state = load_checkpoint_state(Path(checkpoint_path), map_location=device)
    config = state.get("config", {})
    tokenizer = VQVAE(
        in_channels=1,
        hidden_dim=int(config["hidden_dim"]),
        codebook_size=int(state.get("codebook_size", config["codebook_size"])),
        code_dim=int(state.get("code_dim", config["code_dim"])),
    ).to(device)
    tokenizer.load_state_dict(state["model_state"])
    tokenizer.eval()
    for parameter in tokenizer.parameters():
        parameter.requires_grad_(False)
    return tokenizer, state


def train_one_predictor_epoch(
    model,
    tokenizer,
    loader,
    optimizer,
    scaler,
    device,
    bos_token_id: int,
):
    model.train()
    tokenizer.eval()
    total = torch.tensor(0.0, device=device)
    progress = tqdm(
        loader,
        desc="Predictor train",
        leave=False,
        disable=not is_rank_zero(),
    )
    for batch in progress:
        context = batch["context"].to(device)
        target = batch["target"].to(device)
        with torch.no_grad():
            _, codes, _ = tokenizer(target)
            target_tokens = flatten_code_grid(codes)
            decoder_input = prepend_bos_token(target_tokens, bos_token_id)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(context, decoder_input)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), target_tokens.view(-1))
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += loss.detach()
        if is_rank_zero():
            progress.set_postfix({"ce": f"{float(loss.detach().cpu()):.4f}"})
    return reduce_mean(total / max(1, len(loader)))


@torch.no_grad()
def _build_predictor_sample_rows(
    dataset,
    predictor,
    tokenizer,
    sample_ids: list[str],
    device: torch.device,
    bos_token_id: int,
    max_target_tokens: int,
    latent_shape: tuple[int, int],
):
    rows = []
    predictor.eval()
    tokenizer.eval()
    for sample_id in sample_ids:
        item = dataset.get_by_id(sample_id) if hasattr(dataset, "get_by_id") else next(
            sample for sample in dataset if str(sample["id"]) == str(sample_id)
        )
        context = item["context"].unsqueeze(0).to(device)
        target = item["target"].unsqueeze(0).to(device)
        predicted_tokens = greedy_decode_image_tokens(
            predictor, context, bos_token_id=bos_token_id, max_target_tokens=max_target_tokens
        )
        predicted_codes = unflatten_code_grid(predicted_tokens, latent_shape)
        predicted_image = tokenizer.decode_codes(predicted_codes)
        rows.append(
            {
                "left": context[0].cpu(),
                "middle": predicted_image[0].cpu(),
                "right": target[0].cpu(),
            }
        )
    return rows


@torch.no_grad()
def run_predictor_validation(
    model,
    tokenizer,
    manifest_path: str | Path,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    sample_ids: list[str],
    bos_token_id: int,
    latent_shape: tuple[int, int],
):
    dataset = RenderedPairDataset(Path(manifest_path))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    model.eval()
    tokenizer.eval()
    max_target_tokens = latent_shape[0] * latent_shape[1]

    total_loss = 0.0
    total_ce = 0.0
    total_l1 = 0.0
    total_bce = 0.0
    total_accuracy = 0.0
    batches = 0
    for batch in loader:
        context = batch["context"].to(device)
        target = batch["target"].to(device)
        _, codes, _ = tokenizer(target)
        target_tokens = flatten_code_grid(codes)
        decoder_input = prepend_bos_token(target_tokens, bos_token_id)
        logits = model(context, decoder_input)
        token_ce = F.cross_entropy(logits.view(-1, logits.size(-1)), target_tokens.view(-1))

        predicted_tokens = greedy_decode_image_tokens(
            model, context, bos_token_id=bos_token_id, max_target_tokens=max_target_tokens
        )
        predicted_codes = unflatten_code_grid(predicted_tokens, latent_shape)
        predicted_images = tokenizer.decode_codes(predicted_codes)
        image_l1 = F.l1_loss(predicted_images, target)
        image_bce = F.binary_cross_entropy(predicted_images.clamp(1e-6, 1 - 1e-6), target)
        total = token_ce + image_l1 + image_bce

        total_loss += float(total.detach().cpu())
        total_ce += float(token_ce.detach().cpu())
        total_l1 += float(image_l1.detach().cpu())
        total_bce += float(image_bce.detach().cpu())
        total_accuracy += float((predicted_tokens == target_tokens).float().mean().detach().cpu())
        batches += 1

    rows = _build_predictor_sample_rows(
        dataset=dataset,
        predictor=model,
        tokenizer=tokenizer,
        sample_ids=sample_ids,
        device=device,
        bos_token_id=bos_token_id,
        max_target_tokens=max_target_tokens,
        latent_shape=latent_shape,
    )
    denom = max(1, batches)
    return {
        "val_total_loss": total_loss / denom,
        "val_token_ce": total_ce / denom,
        "val_image_l1": total_l1 / denom,
        "val_image_bce": total_bce / denom,
        "token_accuracy": total_accuracy / denom,
        "rows": rows,
    }


def run_predictor_training(
    train_manifest: str | Path,
    val_manifest: str | Path,
    tokenizer_checkpoint: str | Path,
    output_dir: str | Path,
    epochs: int,
    batch_size: int,
    lr: float,
    num_workers: int,
    save_every: int,
    resume: str,
    seed: int,
    device: str,
    d_model: int,
    num_encoder_layers: int,
    num_decoder_layers: int,
    num_heads: int,
    synthetic_csv: str | Path = "",
    synthetic_render_dir: str | Path = "renders/synthetic",
    disable_synthetic: bool = False,
):
    setup_seed(seed)
    output_dir = Path(output_dir)
    device_obj, distributed = init_distributed(device)
    context_augment = build_context_augment()
    target_augment = build_target_augment()
    base_train_dataset = RenderedPairDataset(
        Path(train_manifest),
        context_augment=context_augment,
        target_augment=target_augment,
    )
    val_dataset = RenderedPairDataset(Path(val_manifest))
    train_dataset = base_train_dataset
    if synthetic_csv and not disable_synthetic:
        synthetic_manifest = _prepare_synthetic_manifest(synthetic_csv, synthetic_render_dir)
        synthetic_dataset = RenderedPairDataset(
            synthetic_manifest,
            context_augment=context_augment,
            target_augment=target_augment,
        )
        train_dataset = ConcatDataset([base_train_dataset, synthetic_dataset])
    train_loader, train_sampler = _build_loader(
        train_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
        distributed=distributed,
    )

    tokenizer, tokenizer_state = load_tokenizer_from_checkpoint(tokenizer_checkpoint, device_obj)
    latent_shape = tuple(tokenizer_state["latent_shape"])
    max_target_tokens = int(latent_shape[0] * latent_shape[1])
    bos_token_id = int(tokenizer_state.get("codebook_size", tokenizer.quantizer.codebook_size))

    model = ContextToTokenPredictor(
        codebook_size=tokenizer.quantizer.codebook_size,
        max_target_tokens=max_target_tokens,
        d_model=d_model,
        num_encoder_layers=num_encoder_layers,
        num_decoder_layers=num_decoder_layers,
        num_heads=num_heads,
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
        desc="Predictor epochs",
        disable=not is_rank_zero(),
    )
    for epoch in epoch_progress:
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        train_loss = train_one_predictor_epoch(
            model=model,
            tokenizer=tokenizer,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device_obj,
            bos_token_id=bos_token_id,
        )
        metrics = {"train_token_ce": float(train_loss.detach().cpu())}

        if is_rank_zero():
            unwrapped = _unwrap_model(model)
            validation = run_predictor_validation(
                model=unwrapped,
                tokenizer=tokenizer,
                manifest_path=val_manifest,
                batch_size=batch_size,
                num_workers=num_workers,
                device=device_obj,
                sample_ids=val_sample_ids,
                bos_token_id=bos_token_id,
                latent_shape=latent_shape,
            )
            train_rows = _build_predictor_sample_rows(
                dataset=base_train_dataset,
                predictor=unwrapped,
                tokenizer=tokenizer,
                sample_ids=train_sample_ids,
                device=device_obj,
                bos_token_id=bos_token_id,
                max_target_tokens=max_target_tokens,
                latent_shape=latent_shape,
            )
            save_epoch_collage(train_rows, output_dir / "train_samples" / f"epoch_{epoch:03d}.png")
            save_epoch_collage(
                validation["rows"], output_dir / "val_samples" / f"epoch_{epoch:03d}.png"
            )

            checkpoint_config = {
                "train_manifest": str(train_manifest),
                "val_manifest": str(val_manifest),
                "tokenizer_checkpoint": str(tokenizer_checkpoint),
                "epochs": epochs,
                "batch_size": batch_size,
                "lr": lr,
                "num_workers": num_workers,
                "save_every": save_every,
                "seed": seed,
                "device": device,
                "d_model": d_model,
                "num_encoder_layers": num_encoder_layers,
                "num_decoder_layers": num_decoder_layers,
                "num_heads": num_heads,
                "synthetic_csv": str(synthetic_csv) if synthetic_csv else "",
                "synthetic_render_dir": str(synthetic_render_dir),
                "disable_synthetic": disable_synthetic,
            }
            checkpoint_extra = {
                "latent_shape": latent_shape,
                "max_target_tokens": max_target_tokens,
                "bos_token_id": bos_token_id,
                "codebook_size": tokenizer.quantizer.codebook_size,
                "d_model": d_model,
                "num_encoder_layers": num_encoder_layers,
                "num_decoder_layers": num_decoder_layers,
                "num_heads": num_heads,
            }

            if float(validation["val_total_loss"]) <= best_metric:
                best_metric = float(validation["val_total_loss"])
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
                f"[Predictor][Epoch {epoch}/{epochs}]",
                metrics,
                [
                    "train_token_ce",
                    "val_total_loss",
                    "val_token_ce",
                    "val_image_l1",
                    "val_image_bce",
                    "token_accuracy",
                ],
            )
            tqdm.write(summary)
            epoch_progress.set_postfix(
                {
                    "train": f"{metrics['train_token_ce']:.4f}",
                    "val": f"{metrics['val_total_loss']:.4f}",
                }
            )
        if distributed:
            distributed_barrier(device_obj)

    return metrics


if __name__ == "__main__":
    args = build_predictor_argparser().parse_args()
    run_predictor_training(
        train_manifest=args.train_manifest,
        val_manifest=args.val_manifest,
        tokenizer_checkpoint=args.tokenizer_checkpoint,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        num_workers=args.num_workers,
        save_every=args.save_every,
        resume=args.resume,
        seed=args.seed,
        device=args.device,
        d_model=args.d_model,
        num_encoder_layers=args.num_encoder_layers,
        num_decoder_layers=args.num_decoder_layers,
        num_heads=args.num_heads,
        synthetic_csv=args.synthetic_csv,
        synthetic_render_dir=args.synthetic_render_dir,
        disable_synthetic=args.disable_synthetic,
    )
