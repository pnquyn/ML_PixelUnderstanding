from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from PIL import Image


def _to_uint8(tile) -> np.ndarray:
    array = tile.detach().cpu().squeeze(0).numpy()
    return (np.clip(array, 0.0, 1.0) * 255).astype(np.uint8)


def select_fixed_sample_ids(ids: list[str], count: int, seed: int) -> list[str]:
    chosen = list(ids)
    random.Random(seed).shuffle(chosen)
    return chosen[:count]


def save_epoch_collage(rows: list[dict[str, object]], output_path: Path, pad: int = 4) -> None:
    rendered_rows = []
    for row in rows:
        left = _to_uint8(row["left"])
        middle = _to_uint8(row["middle"])
        right = _to_uint8(row["right"])
        gap = np.zeros((left.shape[0], pad), dtype=np.uint8)
        row_image = np.concatenate([left, gap, middle, gap, right], axis=1)
        rendered_rows.append(row_image)
    separator = np.zeros((pad, rendered_rows[0].shape[1]), dtype=np.uint8)
    canvas = []
    for index, row_image in enumerate(rendered_rows):
        canvas.append(row_image)
        if index < len(rendered_rows) - 1:
            canvas.append(separator)
    collage = np.concatenate(canvas, axis=0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(collage, mode="L").save(output_path)
