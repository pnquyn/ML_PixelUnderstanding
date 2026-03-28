from __future__ import annotations

from typing import Callable

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def resize_and_pad(image: Image.Image, output_size: tuple[int, int]) -> Image.Image:
    out_h, out_w = output_size
    src_w, src_h = image.size
    scale = min(out_w / src_w, out_h / src_h)
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    resized = image.resize((new_w, new_h))
    canvas = Image.new("L", (out_w, out_h), color=0)
    canvas.paste(resized, (0, 0))
    return canvas


def _clip_uint8(image: np.ndarray) -> np.ndarray:
    return np.clip(image, 0, 255).astype(np.uint8)


def build_context_augment() -> Callable[[np.ndarray], np.ndarray]:
    def augment(image: np.ndarray) -> np.ndarray:
        pil_image = Image.fromarray(image)
        pil_image = pil_image.filter(ImageFilter.GaussianBlur(radius=0.5))
        pil_image = ImageEnhance.Contrast(pil_image).enhance(1.02)
        noise = np.random.normal(loc=0.0, scale=4.0, size=image.shape)
        return _clip_uint8(np.array(pil_image, dtype=np.float32) + noise)

    return augment


def build_target_augment() -> Callable[[np.ndarray], np.ndarray]:
    def augment(image: np.ndarray) -> np.ndarray:
        pil_image = Image.fromarray(image)
        pil_image = pil_image.filter(ImageFilter.GaussianBlur(radius=0.3))
        noise = np.random.normal(loc=0.0, scale=2.0, size=image.shape)
        return _clip_uint8(np.array(pil_image, dtype=np.float32) + noise)

    return augment
