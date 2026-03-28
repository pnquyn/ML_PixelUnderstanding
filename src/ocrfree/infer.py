from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from ocrfree.config import CONTEXT_IMAGE_SIZE
from ocrfree.data.preprocessing import resize_and_pad
from ocrfree.models.predictor import ContextToTokenPredictor
from ocrfree.models.vqvae import VQVAE
from ocrfree.training.common import load_checkpoint_state
from ocrfree.training.predictor_trainer import unflatten_code_grid


@torch.no_grad()
def greedy_decode_tokens(model, context: torch.Tensor, bos_token: int, steps: int) -> torch.Tensor:
    decoder_tokens = torch.full(
        (context.size(0), 1),
        bos_token,
        dtype=torch.long,
        device=context.device,
    )
    predictions: list[torch.Tensor] = []
    for _ in range(steps):
        logits = model(context, decoder_tokens)
        next_token = logits[:, -1].argmax(dim=-1, keepdim=True)
        predictions.append(next_token)
        if len(predictions) < steps:
            decoder_tokens = torch.cat([decoder_tokens, next_token], dim=1)
    return torch.cat(predictions, dim=1)


def _resolve_device(device: str) -> torch.device:
    if device == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device)


def load_predictor_bundle(
    predictor_checkpoint: str | Path,
    tokenizer_checkpoint: str | Path,
    device: str | torch.device,
):
    device_obj = device if isinstance(device, torch.device) else _resolve_device(device)
    predictor_state = load_checkpoint_state(Path(predictor_checkpoint), map_location=device_obj)
    tokenizer_state = load_checkpoint_state(Path(tokenizer_checkpoint), map_location=device_obj)

    tokenizer_config = tokenizer_state.get("config", {})
    tokenizer = VQVAE(
        in_channels=1,
        hidden_dim=int(tokenizer_config["hidden_dim"]),
        codebook_size=int(tokenizer_state.get("codebook_size", tokenizer_config["codebook_size"])),
        code_dim=int(tokenizer_state.get("code_dim", tokenizer_config["code_dim"])),
    ).to(device_obj)
    tokenizer.load_state_dict(tokenizer_state["model_state"])
    tokenizer.eval()

    predictor_config = predictor_state.get("config", {})
    predictor = ContextToTokenPredictor(
        codebook_size=int(predictor_state["codebook_size"]),
        max_target_tokens=int(predictor_state["max_target_tokens"]),
        d_model=int(predictor_state.get("d_model", predictor_config["d_model"])),
        num_encoder_layers=int(
            predictor_state.get("num_encoder_layers", predictor_config["num_encoder_layers"])
        ),
        num_decoder_layers=int(
            predictor_state.get("num_decoder_layers", predictor_config["num_decoder_layers"])
        ),
        num_heads=int(predictor_state.get("num_heads", predictor_config["num_heads"])),
    ).to(device_obj)
    predictor.load_state_dict(predictor_state["model_state"])
    predictor.eval()

    return predictor, tokenizer, predictor_state, tokenizer_state, device_obj


def save_predicted_image(image_tensor: torch.Tensor, output_path: Path) -> None:
    array = (
        image_tensor.detach().cpu().squeeze(0).numpy().clip(0.0, 1.0) * 255
    ).astype(np.uint8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array, mode="L").save(output_path)


def load_context_tensor(path: Path) -> torch.Tensor:
    image = Image.open(path).convert("L")
    image = resize_and_pad(image, CONTEXT_IMAGE_SIZE)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).unsqueeze(0).unsqueeze(0)


@torch.no_grad()
def predict_target_image(
    context_tensor: torch.Tensor,
    predictor,
    tokenizer,
    bos_token_id: int,
    steps: int,
    latent_shape: tuple[int, int],
) -> torch.Tensor:
    predicted_tokens = greedy_decode_tokens(
        model=predictor,
        context=context_tensor,
        bos_token=bos_token_id,
        steps=steps,
    )
    predicted_codes = unflatten_code_grid(predicted_tokens, latent_shape)
    return tokenizer.decode_codes(predicted_codes)[0]


def run_single_image_inference(
    input_path: str | Path,
    output_path: str | Path,
    predictor_checkpoint: str | Path,
    tokenizer_checkpoint: str | Path,
    steps: int,
    device: str,
) -> Path:
    predictor, tokenizer, predictor_state, _, device_obj = load_predictor_bundle(
        predictor_checkpoint=predictor_checkpoint,
        tokenizer_checkpoint=tokenizer_checkpoint,
        device=device,
    )
    context_tensor = load_context_tensor(Path(input_path)).to(device_obj)
    latent_shape = tuple(predictor_state["latent_shape"])
    predicted_image = predict_target_image(
        context_tensor=context_tensor,
        predictor=predictor,
        tokenizer=tokenizer,
        bos_token_id=int(predictor_state["bos_token_id"]),
        steps=steps,
        latent_shape=latent_shape,
    )
    output_path = Path(output_path)
    save_predicted_image(predicted_image, output_path)
    return output_path


def run_manifest_inference(
    manifest_path: str | Path,
    output_dir: str | Path,
    predictor_checkpoint: str | Path,
    tokenizer_checkpoint: str | Path,
    steps: int,
    device: str,
) -> list[Path]:
    predictor, tokenizer, predictor_state, _, device_obj = load_predictor_bundle(
        predictor_checkpoint=predictor_checkpoint,
        tokenizer_checkpoint=tokenizer_checkpoint,
        device=device,
    )
    latent_shape = tuple(predictor_state["latent_shape"])
    output_dir = Path(output_dir)
    frame = pd.read_csv(manifest_path)
    written_paths: list[Path] = []
    for row in frame.to_dict(orient="records"):
        sample_id = str(row["id"])
        context_tensor = load_context_tensor(Path(row["context_path"])).to(device_obj)
        predicted_image = predict_target_image(
            context_tensor=context_tensor,
            predictor=predictor,
            tokenizer=tokenizer,
            bos_token_id=int(predictor_state["bos_token_id"]),
            steps=steps,
            latent_shape=latent_shape,
        )
        output_path = output_dir / f"{sample_id}.png"
        save_predicted_image(predicted_image, output_path)
        written_paths.append(output_path)
    return written_paths


def build_infer_argparser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="")
    parser.add_argument("--manifest", default="")
    parser.add_argument("--output", default="")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--predictor-checkpoint", required=True)
    parser.add_argument("--tokenizer-checkpoint", required=True)
    parser.add_argument("--steps", type=int, default=192)
    parser.add_argument("--device", default="cuda")
    return parser


def main() -> None:
    args = build_infer_argparser().parse_args()
    if args.input:
        if not args.output:
            raise ValueError("--output is required when using --input")
        run_single_image_inference(
            input_path=args.input,
            output_path=args.output,
            predictor_checkpoint=args.predictor_checkpoint,
            tokenizer_checkpoint=args.tokenizer_checkpoint,
            steps=args.steps,
            device=args.device,
        )
        return
    if args.manifest:
        if not args.output_dir:
            raise ValueError("--output-dir is required when using --manifest")
        run_manifest_inference(
            manifest_path=args.manifest,
            output_dir=args.output_dir,
            predictor_checkpoint=args.predictor_checkpoint,
            tokenizer_checkpoint=args.tokenizer_checkpoint,
            steps=args.steps,
            device=args.device,
        )
        return
    raise ValueError("provide either --input or --manifest")


if __name__ == "__main__":
    main()
