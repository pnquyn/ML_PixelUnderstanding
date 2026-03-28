from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from ocrfree.config import FONT_SIZE


def _font_candidates() -> list[str]:
    project_root = Path(__file__).resolve().parents[3]
    return [
        str(project_root / "fonts" / "Tinos-Regular.ttf"),
        str(project_root / "fonts" / "times.ttf"),
        str(project_root / "fonts" / "Times New Roman.ttf"),
        "times.ttf",
        "Times New Roman.ttf",
        "C:/Windows/Fonts/times.ttf",
        "C:/Windows/Fonts/timesbd.ttf",
    ]


def _load_font() -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in _font_candidates():
        try:
            return ImageFont.truetype(candidate, FONT_SIZE)
        except OSError:
            continue
    return ImageFont.load_default()


def render_text_image(text: str, width: int, height: int, output_path: Path) -> None:
    image = Image.new("L", (width, height), color=0)
    draw = ImageDraw.Draw(image)
    draw.text((2, 2), text, fill=255, font=_load_font())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def render_split_dataset(csv_path: Path, split_name: str, output_root: Path) -> list[dict[str, Any]]:
    frame = pd.read_csv(csv_path)
    manifest: list[dict[str, Any]] = []
    for row in frame.to_dict(orient="records"):
        sample_id = str(row["id"])
        context_path = output_root / split_name / "context" / f"{sample_id}.png"
        target_path = output_root / split_name / "target" / f"{sample_id}.png"
        render_text_image(str(row["context"]), int(row["max_width"]), 32, context_path)
        render_text_image(str(row["target"]), int(row["max_width"]), 32, target_path)
        manifest.append(
            {
                "id": row["id"],
                "language": row["language"],
                "max_width": int(row["max_width"]),
                "context_path": str(context_path),
                "target_path": str(target_path),
            }
        )
    manifest_path = output_root / split_name / "manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(manifest).to_csv(manifest_path, index=False)
    return manifest
