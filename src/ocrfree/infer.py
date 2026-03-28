from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ocrfree.config import CONTEXT_IMAGE_SIZE
from ocrfree.data.preprocessing import resize_and_pad


@torch.no_grad()
def greedy_decode_tokens(model, context: torch.Tensor, bos_token: int, steps: int) -> torch.Tensor:
    tokens = torch.full((context.size(0), 1), bos_token, dtype=torch.long, device=context.device)
    for _ in range(steps - 1):
        logits = model(context, tokens)
        next_token = logits[:, -1].argmax(dim=-1, keepdim=True)
        tokens = torch.cat([tokens, next_token], dim=1)
    return tokens


def load_predictor_bundle(predictor_checkpoint, tokenizer_checkpoint, device):
    predictor_state = torch.load(predictor_checkpoint, map_location=device)
    tokenizer_state = torch.load(tokenizer_checkpoint, map_location=device)
    return predictor_state, tokenizer_state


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
