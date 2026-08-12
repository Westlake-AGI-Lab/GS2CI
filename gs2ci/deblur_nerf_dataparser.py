"""
Data parser for Deblur-NeRF COLMAP datasets.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional, Type

import cv2
import numpy as np
import torch
import tyro

from gs2ci.gs2ci_colmap_dataparser import GS2CIColmapDataParser, GS2CIColmapDataParserConfig


@dataclass
class DeblurNerfDataParserConfig(GS2CIColmapDataParserConfig):
    """Deblur-NeRF dataset config"""

    _target: Type = field(default_factory=lambda: DeblurNerfDataParser)
    """target class to instantiate"""
    eval_mode: tyro.conf.Suppress[Literal["all"]] = "all"
    """GS2CI retains every registered camera for its SCI trajectory."""
    eval_interval: tyro.conf.Suppress[int] = 8
    images_path: Path = Path("vggt/images")
    """Path to images directory relative to the data path."""
    downscale_factor: tyro.conf.Suppress[Optional[int]] = 1
    """The downscale factor for the images. Default: 1."""
    colmap_path: Path = Path("sparse")
    """Path to the colmap reconstruction directory relative to the data path."""
    drop_distortion: tyro.conf.Suppress[bool] = False
    """Whether to drop the camera distortion parameters. Default: False."""
    scale_factor: tyro.conf.Suppress[float] = 1.0
    """[IMPORTANT] How much to scale the camera origins by.
    Default: 0.25 suggested for LLFF datasets with COLMAP.
    """


@dataclass
class DeblurNerfDataParser(GS2CIColmapDataParser):
    """Deblur-NeRF COLMAP dataset parser"""

    config: DeblurNerfDataParserConfig
    _downscale_factor: Optional[int] = None

    def _get_all_images_and_cameras(self, recon_dir: Path):
        out = super()._get_all_images_and_cameras(recon_dir)
        out["frames"] = sorted(out["frames"], key=lambda x: x["file_path"])
        return out

    def _check_outputs(self, outputs):
        """
        Check if the colmap outputs are estimated on downscaled data. If so, correct the camera parameters.
        """
        if len(outputs.image_filenames) == 0:
            return outputs

        first_image_path = outputs.image_filenames[0]
        try:
            if first_image_path.suffix.lower() == '.npy':
                image = np.load(str(first_image_path))
                if image is None:
                    raise ValueError(f"Failed to load npy file: {first_image_path}")
                h, w = image.shape[:2]
            else:
                image = cv2.imread(str(first_image_path))
                if image is None:
                    raise ValueError(f"Failed to load image: {first_image_path}")
                h, w = image.shape[:2]
        except Exception as e:
            print(f"[ERROR] Error loading file: {e}")
            raise

        if outputs.cameras is None:
            raise ValueError("No camera data found in the dataset.")

        cx = outputs.cameras.cx[0]
        cy = outputs.cameras.cy[0]
        ideal_cx = torch.tensor(w / 2)
        ideal_cy = torch.tensor(h / 2)

        if not torch.allclose(cx, ideal_cx, rtol=0.3):
            x_scale = cx / ideal_cx
            print(f"[WARN] cx is not at the center of the image, correcting... cx scale: {x_scale}")
            if x_scale < 1:
                outputs.cameras.fx *= round(1 / x_scale.item())
                outputs.cameras.cx *= round(1 / x_scale.item())
                outputs.cameras.width *= round(1 / x_scale.item())
            else:
                outputs.cameras.fx /= round(x_scale.item())
                outputs.cameras.cx /= round(x_scale.item())
                outputs.cameras.width //= round(x_scale.item())

        if not torch.allclose(cy, ideal_cy, rtol=0.3):
            y_scale = cy / ideal_cy
            print(f"[WARN] cy is not at the center of the image, correcting... cy scale: {y_scale}")
            if y_scale < 1:
                outputs.cameras.fy *= round(1 / y_scale.item())
                outputs.cameras.cy *= round(1 / y_scale.item())
                outputs.cameras.height *= round(1 / y_scale.item())
            else:
                outputs.cameras.fy /= round(y_scale.item())
                outputs.cameras.cy /= round(y_scale.item())
                outputs.cameras.height //= round(y_scale.item())

        return outputs

    def _check_suffixes(self, filenames):
        """
        Check if the file path exists. if not, check if the file path with the correct suffix exists.
        """
        if len(filenames) == 0:
            return filenames

        for i, filename in enumerate(filenames):
            if not filename.exists():
                flag_found = False
                exts = [".png", ".PNG", ".jpg", ".JPG", ".npy", ".NPY"]
                for ext in exts:
                    new_filename = filename.with_suffix(ext)
                    if new_filename.exists():
                        filenames[i] = new_filename
                        flag_found = True
                        break
                if not flag_found:
                    print(f"[WARN] {filename} not found in the images directory.")

        return filenames

    def _find_measurement_file(self) -> Path:
        """Find the SCI measurement file for this dataset.

        The public data preparation script stores the measurement at
        ``images/meas.npy``. ``images_path`` instead points at the proxy images
        referenced by COLMAP, so it must not redirect measurement loading away
        from the canonical SCI input.
        """
        measurement = self.config.data / "images" / "meas.npy"
        if measurement.is_file():
            return measurement

        # Research cases created before the public layout used this exact name.
        # Keep the explicit compatibility path so archived launchers remain
        # runnable, without reviving wildcard or cross-directory discovery.
        legacy_measurement = self.config.data / "images" / "meas_25.npy"
        if legacy_measurement.is_file():
            print(
                f"[WARN] Using legacy SCI measurement path {legacy_measurement}; "
                "new scenes should use images/meas.npy."
            )
            return legacy_measurement

        raise FileNotFoundError(
            f"SCI measurement not found at the canonical public path: {measurement}. "
            "Run scripts/prepare_sci_data.py to create the GS2CI scene layout."
        )

    def _generate_dataparser_outputs(self, split="train"):
        assert self.config.data.exists(), f"Data directory {self.config.data} does not exist."

        print("[INFO] Loading all camera poses for the trajectory.")
        outputs = super()._generate_dataparser_outputs("train")

        # Train against one SCI measurement while retaining every camera pose.
        if split == "train":
            image_npyfile = self._find_measurement_file()
            num_cameras = len(outputs.cameras)
            outputs.image_filenames = [image_npyfile]
            print(f"[INFO] Found {num_cameras} cameras in total.")
            print(f"[INFO] Using SCI measurement for training: {image_npyfile}")
            print(f"[INFO] All {num_cameras} camera poses will be used for building the trajectory.")
        else:
            outputs.image_filenames = []
            print("[INFO] No images selected for evaluation/testing.")

        if self.config.drop_distortion:
            for camera in outputs.cameras:
                camera.distortion_params = None
        outputs.image_filenames = self._check_suffixes(outputs.image_filenames)
        outputs = self._check_outputs(outputs)

        return outputs
