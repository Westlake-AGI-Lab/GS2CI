"""Nerfstudio input dataset with native NumPy SCI measurement support."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from nerfstudio.data.datasets.base_dataset import InputDataset


class SCIInputDataset(InputDataset):
    """Load floating-point ``.npy`` measurements without patching Nerfstudio."""

    def _load_numpy_measurement(self, image_idx: int) -> torch.Tensor:
        path = self._dataparser_outputs.image_filenames[image_idx]
        array = np.load(path).astype(np.float32)
        if array.ndim == 2:
            array = np.repeat(array[..., None], 3, axis=-1)
        if array.ndim != 3:
            raise ValueError(f"Expected an HxWxC SCI measurement, got {array.shape} from {path}")
        if array.shape[0] in (1, 3, 4) and array.shape[-1] not in (1, 3, 4):
            array = np.moveaxis(array, 0, -1)
        if array.shape[-1] == 1:
            array = np.repeat(array, 3, axis=-1)
        if array.shape[-1] != 3:
            raise ValueError(f"Expected three measurement channels, got {array.shape} from {path}")

        image = torch.from_numpy(np.ascontiguousarray(array))
        if self.scale_factor != 1.0:
            image = F.interpolate(
                image.permute(2, 0, 1).unsqueeze(0),
                scale_factor=self.scale_factor,
                mode="bilinear",
                align_corners=False,
            ).squeeze(0).permute(1, 2, 0)
        return image

    def get_image_float32(self, image_idx: int) -> torch.Tensor:
        path = self._dataparser_outputs.image_filenames[image_idx]
        if path.suffix.lower() == ".npy":
            return self._load_numpy_measurement(image_idx)
        return super().get_image_float32(image_idx)

    def get_image_uint8(self, image_idx: int) -> torch.Tensor:
        path = self._dataparser_outputs.image_filenames[image_idx]
        if path.suffix.lower() == ".npy":
            image = self._load_numpy_measurement(image_idx)
            return (image.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
        return super().get_image_uint8(image_idx)
