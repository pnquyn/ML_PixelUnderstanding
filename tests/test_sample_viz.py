from pathlib import Path

import torch
from PIL import Image

from ocrfree.training.sample_viz import save_epoch_collage


def test_save_epoch_collage_writes_png(tmp_path: Path) -> None:
    rows = []
    for _ in range(4):
        rows.append(
            {
                "left": torch.zeros(1, 32, 64),
                "middle": torch.ones(1, 32, 64),
                "right": torch.zeros(1, 32, 64),
            }
        )
    output_path = tmp_path / "samples" / "epoch_001.png"
    save_epoch_collage(rows, output_path)
    image = Image.open(output_path)
    assert output_path.exists()
    assert image.size[0] > 64
    assert image.size[1] > 32
