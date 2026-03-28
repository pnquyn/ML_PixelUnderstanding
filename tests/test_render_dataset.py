from pathlib import Path

import pandas as pd
from PIL import Image

from ocrfree.data.rendering import _font_candidates, render_split_dataset, render_text_image


def test_render_text_image_respects_canvas_size(tmp_path: Path) -> None:
    out_path = tmp_path / "sample.png"
    render_text_image(
        text="hello world",
        width=200,
        height=32,
        output_path=out_path,
    )
    image = Image.open(out_path)
    assert image.size == (200, 32)


def test_font_candidates_prefer_project_local_fonts() -> None:
    candidates = _font_candidates()
    assert candidates
    assert Path(candidates[0]).as_posix().endswith("fonts/Tinos-Regular.ttf")


def test_render_split_dataset_creates_manifest_and_images(tmp_path: Path) -> None:
    csv_path = tmp_path / "mini.csv"
    pd.DataFrame(
        [
            {
                "id": 1,
                "language": "English",
                "context": "hello there",
                "target": "general kenobi",
                "max_width": 240,
            }
        ]
    ).to_csv(csv_path, index=False)

    manifest = render_split_dataset(
        csv_path=csv_path,
        split_name="train",
        output_root=tmp_path / "renders",
    )

    assert len(manifest) == 1
    assert (tmp_path / "renders" / "train" / "context" / "1.png").exists()
    assert (tmp_path / "renders" / "train" / "target" / "1.png").exists()
