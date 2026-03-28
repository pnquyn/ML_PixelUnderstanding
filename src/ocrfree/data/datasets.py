from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from ocrfree.config import CONTEXT_IMAGE_SIZE, TARGET_IMAGE_SIZE
from ocrfree.data.preprocessing import resize_and_pad


class RenderedTargetDataset(Dataset):
    def __init__(
        self,
        manifest_path: Path,
        target_augment: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.frame = pd.read_csv(manifest_path)
        self.index_by_id = {str(row["id"]): idx for idx, row in self.frame.iterrows()}
        self.target_augment = target_augment

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        row = self.frame.iloc[index]
        target = resize_and_pad(Image.open(row["target_path"]).convert("L"), TARGET_IMAGE_SIZE)
        target_array = np.asarray(target, dtype=np.uint8)
        if self.target_augment is not None:
            target_array = self.target_augment(target_array)
        target_tensor = torch.from_numpy(target_array.astype(np.float32) / 255.0).unsqueeze(0)
        return {"id": str(row["id"]), "target": target_tensor}

    def get_by_id(self, sample_id: str) -> dict[str, torch.Tensor | str]:
        return self[self.index_by_id[str(sample_id)]]


class RenderedPairDataset(Dataset):
    def __init__(
        self,
        manifest_path: Path,
        context_augment: Callable[[np.ndarray], np.ndarray] | None = None,
        target_augment: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.frame = pd.read_csv(manifest_path)
        self.index_by_id = {str(row["id"]): idx for idx, row in self.frame.iterrows()}
        self.context_augment = context_augment
        self.target_augment = target_augment

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        row = self.frame.iloc[index]
        context = resize_and_pad(Image.open(row["context_path"]).convert("L"), CONTEXT_IMAGE_SIZE)
        target = resize_and_pad(Image.open(row["target_path"]).convert("L"), TARGET_IMAGE_SIZE)
        context_array = np.asarray(context, dtype=np.uint8)
        target_array = np.asarray(target, dtype=np.uint8)
        if self.context_augment is not None:
            context_array = self.context_augment(context_array)
        if self.target_augment is not None:
            target_array = self.target_augment(target_array)
        context_tensor = torch.from_numpy(context_array.astype(np.float32) / 255.0).unsqueeze(0)
        target_tensor = torch.from_numpy(target_array.astype(np.float32) / 255.0).unsqueeze(0)
        return {"id": str(row["id"]), "context": context_tensor, "target": target_tensor}

    def get_by_id(self, sample_id: str) -> dict[str, torch.Tensor | str]:
        return self[self.index_by_id[str(sample_id)]]
