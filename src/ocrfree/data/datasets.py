from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from ocrfree.config import CONTEXT_IMAGE_SIZE, TARGET_IMAGE_SIZE
from ocrfree.data.preprocessing import resize_and_pad


class RenderedPairDataset(Dataset):
    def __init__(self, manifest_path: Path) -> None:
        self.frame = pd.read_csv(manifest_path)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.frame.iloc[index]
        context = resize_and_pad(Image.open(row["context_path"]).convert("L"), CONTEXT_IMAGE_SIZE)
        target = resize_and_pad(Image.open(row["target_path"]).convert("L"), TARGET_IMAGE_SIZE)
        context_tensor = torch.from_numpy(np.asarray(context, dtype=np.float32) / 255.0).unsqueeze(0)
        target_tensor = torch.from_numpy(np.asarray(target, dtype=np.float32) / 255.0).unsqueeze(0)
        return {"context": context_tensor, "target": target_tensor}
