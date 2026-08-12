"""COLMAP data parser used by the public GS2CI training pipeline.

The public method consumes the selected COLMAP reconstruction directly,
preserves its input gauge when requested, and can initialize every view with a
shared focal length.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Type

import numpy as np
import torch

from nerfstudio.cameras import camera_utils
from nerfstudio.cameras.cameras import CAMERA_MODEL_TO_TYPE, Cameras
from nerfstudio.data.dataparsers.base_dataparser import DataparserOutputs
from nerfstudio.data.dataparsers.colmap_dataparser import ColmapDataParser, ColmapDataParserConfig
from nerfstudio.data.scene_box import SceneBox
from nerfstudio.data.utils import colmap_parsing_utils as colmap_utils


@dataclass
class GS2CIColmapDataParserConfig(ColmapDataParserConfig):
    """Configuration for the formal COLMAP data path."""

    _target: Type = field(default_factory=lambda: GS2CIColmapDataParser)

    preserve_input_scale: bool = True
    """Keep the input COLMAP gauge instead of normalizing camera translations."""

    use_unified_focal_length: bool = True
    """If True, initialize all cameras with the mean focal length."""


class GS2CIColmapDataParser(ColmapDataParser):
    """Load formal GS2CI inputs from one selected COLMAP reconstruction."""

    config: GS2CIColmapDataParserConfig

    def _generate_dataparser_outputs(self, split: str = "train", **kwargs):
        assert self.config.data.exists(), f"Data directory {self.config.data} does not exist."
        colmap_path = self.config.data / self.config.colmap_path
        assert colmap_path.exists(), f"Colmap path {colmap_path} does not exist."

        meta = self._get_all_images_and_cameras(colmap_path)
        camera_type = CAMERA_MODEL_TO_TYPE[meta["camera_model"]]

        image_filenames = []
        mask_filenames = []
        depth_filenames = []
        poses = []
        fx, fy, cx, cy = [], [], [], []
        height, width = [], []
        distort = []

        for frame in meta["frames"]:
            fx.append(float(frame["fl_x"]))
            fy.append(float(frame["fl_y"]))
            cx.append(float(frame["cx"]))
            cy.append(float(frame["cy"]))
            height.append(int(frame["h"]))
            width.append(int(frame["w"]))
            distort.append(
                camera_utils.get_distortion_params(
                    k1=float(frame.get("k1", 0.0)),
                    k2=float(frame.get("k2", 0.0)),
                    k3=float(frame.get("k3", 0.0)),
                    k4=float(frame.get("k4", 0.0)),
                    p1=float(frame.get("p1", 0.0)),
                    p2=float(frame.get("p2", 0.0)),
                )
            )
            image_filenames.append(Path(frame["file_path"]))
            poses.append(frame["transform_matrix"])
            if "mask_path" in frame:
                mask_filenames.append(Path(frame["mask_path"]))
            if "depth_path" in frame:
                depth_filenames.append(Path(frame["depth_path"]))

        assert len(mask_filenames) == 0 or (len(mask_filenames) == len(image_filenames))
        assert len(depth_filenames) == 0 or (len(depth_filenames) == len(image_filenames))

        missing_images = [path for path in image_filenames if not path.is_file()]
        if missing_images:
            expected_dir = self.config.data / self.config.images_path
            preview = "\n".join(f"  {path}" for path in missing_images[:5])
            remainder = len(missing_images) - 5
            if remainder > 0:
                preview += f"\n  ... and {remainder} more"
            raise FileNotFoundError(
                "COLMAP image lookup failed. The reconstruction's registered image names "
                f"must exist under the configured images directory {expected_dir}.\n"
                f"Missing files:\n{preview}\n"
                "For scenes produced by scripts/prepare_sci_data.py and scripts/run_vggt.py, "
                "use --images-path vggt/images. These files provide the camera image geometry; "
                "GS2CI training still loads the SCI measurement from images/meas.npy."
            )

        poses = torch.from_numpy(np.array(poses).astype(np.float32))

        poses, transform_matrix = camera_utils.auto_orient_and_center_poses(
            poses,
            method=self.config.orientation_method,
            center_method=self.config.center_method,
        )

        scale_factor = 1.0
        if self.config.auto_scale_poses:
            scale_factor /= float(torch.max(torch.abs(poses[:, :3, 3])))
        scale_factor *= self.config.scale_factor
        if self.config.preserve_input_scale:
            scale_factor = 1.0
        poses[:, :3, 3] *= scale_factor

        indices = self._get_image_indices(image_filenames, split)

        image_filenames, mask_filenames, depth_filenames, downscale_factor = self._setup_downscale_factor(
            image_filenames, mask_filenames, depth_filenames
        )

        image_filenames = [image_filenames[i] for i in indices]
        mask_filenames = [mask_filenames[i] for i in indices] if len(mask_filenames) > 0 else []
        depth_filenames = [depth_filenames[i] for i in indices] if len(depth_filenames) > 0 else []

        idx_tensor = torch.tensor(indices, dtype=torch.long)
        poses = poses[idx_tensor]

        aabb_scale = self.config.scene_scale
        scene_box = SceneBox(
            aabb=torch.tensor(
                [[-aabb_scale, -aabb_scale, -aabb_scale], [aabb_scale, aabb_scale, aabb_scale]], dtype=torch.float32
            )
        )

        fx = torch.tensor(fx, dtype=torch.float32)[idx_tensor]
        fy = torch.tensor(fy, dtype=torch.float32)[idx_tensor]
        cx = torch.tensor(cx, dtype=torch.float32)[idx_tensor]
        cy = torch.tensor(cy, dtype=torch.float32)[idx_tensor]
        height = torch.tensor(height, dtype=torch.int32)[idx_tensor]
        width = torch.tensor(width, dtype=torch.int32)[idx_tensor]
        distortion_params = torch.stack(distort, dim=0)[idx_tensor]

        if self.config.use_unified_focal_length:
            fx_mean = fx.mean()
            fy_mean = fy.mean()
            fx = torch.full_like(fx, fx_mean)
            fy = torch.full_like(fy, fy_mean)

        cameras = Cameras(
            fx=fx, fy=fy, cx=cx, cy=cy,
            distortion_params=distortion_params,
            height=height, width=width,
            camera_to_worlds=poses[:, :3, :4],
            camera_type=camera_type,
        )
        cameras.rescale_output_resolution(scaling_factor=1.0 / downscale_factor)

        if "applied_transform" in meta:
            applied_transform = torch.tensor(meta["applied_transform"], dtype=transform_matrix.dtype)
            transform_matrix = transform_matrix @ torch.cat(
                [applied_transform, torch.tensor([[0, 0, 0, 1]], dtype=transform_matrix.dtype)], 0
            )
        if "applied_scale" in meta:
            applied_scale = float(meta["applied_scale"])
            scale_factor *= applied_scale

        metadata = {}
        if self.config.load_3D_points:
            metadata.update(self._load_3D_points(colmap_path, transform_matrix, scale_factor))

        dataparser_outputs = DataparserOutputs(
            image_filenames=image_filenames,
            cameras=cameras,
            scene_box=scene_box,
            mask_filenames=mask_filenames if len(mask_filenames) > 0 else None,
            dataparser_scale=scale_factor,
            dataparser_transform=transform_matrix,
            metadata={
                "depth_filenames": depth_filenames if len(depth_filenames) > 0 else None,
                "depth_unit_scale_factor": self.config.depth_unit_scale_factor,
                **metadata,
            },
        )
        return dataparser_outputs

    def _load_3D_points(self, colmap_path: Path, transform_matrix: torch.Tensor, scale_factor: float):
        """Load and transform the selected COLMAP sparse point cloud."""
        if (colmap_path / "points3D.txt").exists():
            colmap_points = colmap_utils.read_points3D_text(colmap_path / "points3D.txt")
        elif (colmap_path / "points3D.bin").exists():
            colmap_points = colmap_utils.read_points3D_binary(colmap_path / "points3D.bin")
        else:
            raise ValueError(f"Could not find points3D.txt or points3D.bin in {colmap_path}")

        xyz = np.array([point.xyz for point in colmap_points.values()], dtype=np.float32)
        rgb = np.array([point.rgb for point in colmap_points.values()], dtype=np.uint8)
        error = np.array([point.error for point in colmap_points.values()], dtype=np.float32)
        num_observations = np.array(
            [len(point.image_ids) for point in colmap_points.values()], dtype=np.int64
        )

        points3D = torch.from_numpy(xyz.astype(np.float32))
        points3D = (
            torch.cat((points3D, torch.ones_like(points3D[..., :1])), -1)
            @ transform_matrix.T
        )
        points3D = points3D[..., :3] * scale_factor

        points3D_rgb = torch.from_numpy(rgb)
        points3D_error = torch.from_numpy(error)
        points3D_num_points = torch.from_numpy(num_observations)

        return {
            "points3D_xyz": points3D,
            "points3D_rgb": points3D_rgb,
            "points3D_error": points3D_error,
            "points3D_num_points2D": points3D_num_points,
        }
