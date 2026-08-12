"""Camera-pose refinement for the public GS2CI pipeline.

The reported method starts from the input COLMAP cameras and learns one local
SE(3) delta per SCI view.  The optimized camera-to-world transform is
``c2w_colmap @ Exp(delta_local)``.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import List, Literal, Optional, Type, Union

import pypose as pp
import torch
import torch.nn.functional as F
from torch import Tensor

from nerfstudio.cameras.camera_optimizers import CameraOptimizer, CameraOptimizerConfig
from nerfstudio.cameras.cameras import Cameras


TrajSamplingMode = Literal["uniform", "start", "mid", "end"]


@dataclass
class GS2CICameraOptimizerConfig(CameraOptimizerConfig):
    """Configuration for COLMAP-initialized local pose refinement."""

    _target: Type = field(default_factory=lambda: GS2CICameraOptimizer)

    mode: Literal["off", "colmap"] = "colmap"
    """Disable refinement or learn local deltas from the selected base poses."""

    num_cameras_update: int = 8
    """Initial camera count; resized to the dataset camera count before training."""

    pose_init: Literal["colmap", "random"] = "colmap"
    """Use the selected COLMAP poses or deterministic seeded look-at poses."""

    pose_parameterization: Literal["delta"] = "delta"
    """The public ablation runtime retains local-delta pose refinement."""

    random_translation_scale: float = 1.0
    enable_pose_regularization: bool = False
    trans_l2_penalty: float = 0.0
    rot_l2_penalty: float = 0.0


class GS2CICameraOptimizer(CameraOptimizer):
    """Refine COLMAP cameras with one learnable local SE(3) delta per view."""

    config: GS2CICameraOptimizerConfig

    def __init__(
        self,
        config: GS2CICameraOptimizerConfig,
        cameras: Optional[Cameras] = None,
        device: Union[torch.device, str] = "cpu",
        **kwargs,
    ) -> None:
        super().__init__(CameraOptimizerConfig(), num_cameras=0, device=device)
        self.config = config
        self.device = device
        self.all_cameras = cameras
        self.scene_center: Optional[Tensor] = None
        self.scene_radius: Optional[Tensor] = None

        self.num_control_knots = self.config.num_cameras_update
        if self.config.mode == "colmap":
            self.pose_adjustment = self._zero_pose_adjustment(self.num_control_knots)

    def _zero_pose_adjustment(self, num_cameras: int) -> pp.Parameter:
        """Create zero local deltas for ``num_cameras`` views."""

        return pp.Parameter(
            pp.randn_se3(
                (1, num_cameras),
                sigma=0,
                device=self.device,
            )
        )

    def set_scene_hint(self, center: Tensor, radius: Tensor) -> None:
        """Provide a robust scene extent for random camera-pose initialization."""

        center = center.detach().to(self.device).reshape(-1)
        radius = torch.as_tensor(radius, device=self.device, dtype=center.dtype).detach().reshape(())
        if center.numel() != 3 or not torch.isfinite(center).all() or not torch.isfinite(radius):
            return
        self.scene_center = center.reshape(3)
        self.scene_radius = radius.clamp_min(
            torch.tensor(0.25, device=self.device, dtype=center.dtype)
        )

    def set_cameras(self, cameras: Cameras) -> None:
        """Store the COLMAP cameras and size the local-delta parameter once."""

        if cameras is None:
            return

        self.all_cameras = []
        for index in range(len(cameras)):
            camera = deepcopy(cameras[index : index + 1])
            camera_to_worlds = camera.camera_to_worlds
            if camera_to_worlds.shape[-2] == 3:
                homogeneous_row = camera_to_worlds.new_tensor([0, 0, 0, 1])
                homogeneous_row = homogeneous_row.unsqueeze(0).unsqueeze(0)
                camera.camera_to_worlds = torch.cat(
                    [camera_to_worlds, homogeneous_row], dim=1
                )
            self.all_cameras.append(camera)

        num_cameras = len(cameras)
        self.num_cameras = num_cameras
        if self.config.pose_init == "random":
            self._randomize_camera_poses()

        if self.config.mode == "colmap" and self.num_control_knots != num_cameras:
            # The pipeline calls set_cameras before constructing optimizers.  Do
            # not call it with a different camera count after optimizer setup,
            # because replacing this Parameter would invalidate that optimizer.
            self.num_control_knots = num_cameras
            self.pose_adjustment = self._zero_pose_adjustment(num_cameras)

    @staticmethod
    def _look_at_rotation(position: Tensor, target: Tensor) -> Tensor:
        """Build an OpenGL camera-to-world rotation whose -Z axis views target."""

        forward = F.normalize(target - position, dim=0)
        up = position.new_tensor([0.0, 0.0, 1.0])
        if torch.abs(torch.dot(forward, up)) > 0.95:
            up = position.new_tensor([0.0, 1.0, 0.0])
        right = F.normalize(torch.cross(forward, up, dim=0), dim=0)
        true_up = torch.cross(right, forward, dim=0)
        return torch.stack([right, true_up, -forward], dim=1)

    def _randomize_camera_poses(self) -> None:
        """Replace COLMAP poses with seeded, scene-visible look-at poses."""

        if not self.all_cameras:
            return
        c2ws = torch.stack(
            [camera.camera_to_worlds for camera in self.all_cameras]
        ).squeeze(1)
        translations = c2ws[:, :3, 3]
        if self.scene_center is None or self.scene_radius is None:
            center = translations.mean(dim=0)
            extent = translations.amax(dim=0) - translations.amin(dim=0)
            radius = extent.max().clamp_min(translations.new_tensor(1.0))
        else:
            center = self.scene_center.to(device=translations.device, dtype=translations.dtype)
            radius = self.scene_radius.to(device=translations.device, dtype=translations.dtype)

        count = len(self.all_cameras)
        angles = (
            translations.new_zeros(1)
            if count == 1
            else torch.linspace(-0.65, 0.65, count, device=translations.device, dtype=translations.dtype)
        )
        forward_side = translations.new_tensor([0.0, -1.0, 0.0])
        lateral = translations.new_tensor([1.0, 0.0, 0.0])
        vertical = translations.new_tensor([0.0, 0.0, 1.0])

        for index, angle in enumerate(angles):
            offset = (
                forward_side
                + 0.35 * torch.sin(angle) * lateral
                + 0.12 * torch.cos(1.7 * angle) * vertical
            )
            jitter = (torch.rand(3, device=translations.device, dtype=translations.dtype) - 0.5) * 0.08
            offset = F.normalize(offset + jitter, dim=0)
            position = center + offset * radius * float(self.config.random_translation_scale)
            randomized = self.all_cameras[index].camera_to_worlds.clone()
            randomized[0, :3, :3] = self._look_at_rotation(position, center)
            randomized[0, :3, 3] = position
            self.all_cameras[index].camera_to_worlds = randomized

    def forward(self, indices: Tensor, mode: TrajSamplingMode = "mid"):
        """Return identity; camera deltas are applied by :meth:`apply_to_camera`."""

        return pp.identity_SE3(*indices.shape, device=self.device)

    def apply_to_raybundle(self, *args, **kwargs):
        raise NotImplementedError("Not implemented in GS2CI.")

    def _pose_delta_vectors(self) -> Tensor:
        """Return the learnable ``[num_cameras, 6]`` local tangent vectors."""

        if self.config.mode == "off":
            raise RuntimeError("Pose deltas are unavailable when camera refinement is disabled")
        vectors = self.pose_adjustment.tensor()
        if vectors.ndim == 3 and vectors.shape[0] == 1:
            vectors = vectors.squeeze(0)
        if vectors.ndim != 2 or vectors.shape[-1] != 6:
            raise RuntimeError(
                "GS2CI camera pose parameters must be a [num_cameras, 6] "
                f"se(3) tangent tensor, got {tuple(vectors.shape)}"
            )
        return vectors

    def apply_to_camera(
        self, camera: Cameras, mode: TrajSamplingMode
    ) -> List[Cameras]:
        """Return every base camera after applying its learned local delta."""

        if self.all_cameras is None:
            return [deepcopy(camera)]
        if self.config.mode == "off":
            return [deepcopy(base_camera) for base_camera in self.all_cameras]
        colmap_c2ws = torch.stack(
            [base_camera.camera_to_worlds for base_camera in self.all_cameras]
        ).squeeze(1)
        delta_matrices = pp.se3(self._pose_delta_vectors()).Exp().matrix()
        adjusted_c2ws = torch.matmul(colmap_c2ws, delta_matrices).unsqueeze(1)

        adjusted_cameras = []
        for index, base_camera in enumerate(self.all_cameras):
            adjusted_camera = deepcopy(base_camera)
            adjusted_camera.camera_to_worlds = adjusted_c2ws[index]
            adjusted_cameras.append(adjusted_camera)
        return adjusted_cameras

    def get_metrics_dict(self, metrics_dict: dict) -> None:
        """Report the magnitude of the learned delta relative to COLMAP."""

        if self.config.mode == "off":
            return
        if self.all_cameras is not None:
            metrics_dict["camera_opt_num_views"] = len(self.all_cameras)

        vectors = self._pose_delta_vectors()
        translation_norm = torch.linalg.vector_norm(vectors[..., :3], dim=-1)
        rotation_norm = torch.linalg.vector_norm(vectors[..., 3:], dim=-1)
        metrics_dict["camera_opt_translation_mean"] = translation_norm.mean()
        metrics_dict["camera_opt_translation_max"] = translation_norm.max()
        metrics_dict["camera_opt_rotation_mean"] = rotation_norm.mean()
        metrics_dict["camera_opt_rotation_max"] = rotation_norm.max()

    def get_loss_dict(self, loss_dict: dict) -> None:
        """Optionally regularize pose deltas for research-only controls."""

        if self.config.mode == "off" or not self.config.enable_pose_regularization:
            return
        vectors = self._pose_delta_vectors()
        loss_dict["camera_opt_regularizer"] = (
            torch.linalg.vector_norm(vectors[..., :3], dim=-1).mean()
            * self.config.trans_l2_penalty
            + torch.linalg.vector_norm(vectors[..., 3:], dim=-1).mean()
            * self.config.rot_l2_penalty
        )

    def get_param_groups(self, param_groups: dict) -> None:
        """Expose local pose deltas to the camera optimizer group."""

        if self.config.mode != "off":
            param_groups["camera_opt"] = list(self.parameters())
