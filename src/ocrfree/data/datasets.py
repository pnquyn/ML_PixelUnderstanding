from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from ocrfree.config import CONTEXT_IMAGE_SIZE, TARGET_IMAGE_SIZE
from ocrfree.data.preprocessing import resize_and_pad


class RenderedTargetDataset(Dataset):
    def __init__(self, manifest_path: Path) -> None:
        self.frame = pd.read_csv(manifest_path)
        self.index_by_id = {str(row["id"]): idx for idx, row in self.frame.iterrows()}

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        row = self.frame.iloc[index]
        target = resize_and_pad(Image.open(row["target_path"]).convert("L"), TARGET_IMAGE_SIZE)
        target_tensor = torch.from_numpy(np.asarray(target, dtype=np.float32) / 255.0).unsqueeze(0)
        return {"id": str(row["id"]), "target": target_tensor}

    def get_by_id(self, sample_id: str) -> dict[str, torch.Tensor | str]:
        return self[self.index_by_id[str(sample_id)]]


class RenderedPairDataset(Dataset):
    def __init__(self, manifest_path: Path) -> None:
        self.frame = pd.read_csv(manifest_path)
        self.index_by_id = {str(row["id"]): idx for idx, row in self.frame.iterrows()}

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        row = self.frame.iloc[index]
        context = resize_and_pad(Image.open(row["context_path"]).convert("L"), CONTEXT_IMAGE_SIZE)
        target = resize_and_pad(Image.open(row["target_path"]).convert("L"), TARGET_IMAGE_SIZE)
        context_tensor = torch.from_numpy(np.asarray(context, dtype=np.float32) / 255.0).unsqueeze(0)
        target_tensor = torch.from_numpy(np.asarray(target, dtype=np.float32) / 255.0).unsqueeze(0)
        return {"id": str(row["id"]), "context": context_tensor, "target": target_tensor}

    def get_by_id(self, sample_id: str) -> dict[str, torch.Tensor | str]:
        return self[self.index_by_id[str(sample_id)]]
