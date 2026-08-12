"""Viewer support for GS2CI."""

from __future__ import annotations

from typing import Dict, Literal, Optional, Tuple

import numpy as np
import torch
import viser
import viser.transforms as vtf

from nerfstudio.cameras.cameras import Cameras
from nerfstudio.data.datasets.base_dataset import InputDataset
from nerfstudio.viewer.viewer import Viewer, VISER_NERFSTUDIO_SCALE_RATIO

from gs2ci.gs2ci_camera_optimizer import GS2CICameraOptimizer


class GS2CIViewer(Viewer):
    """Viewer that understands GS2CI's one-measurement, many-camera training data."""

    @staticmethod
    def _scalar(value) -> float:
        if torch.is_tensor(value):
            return float(value.detach().cpu().reshape(-1)[0].item())
        return float(np.asarray(value).reshape(-1)[0])

    @staticmethod
    def _to_homogeneous_c2w(c2w: torch.Tensor) -> torch.Tensor:
        while c2w.ndim > 2:
            c2w = c2w[0]
        if c2w.shape[-2:] == (3, 4):
            bottom = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=c2w.dtype, device=c2w.device)
            c2w = torch.cat([c2w, bottom], dim=0)
        if c2w.shape[-2:] != (4, 4):
            raise ValueError(f"Expected camera_to_worlds with shape (3,4) or (4,4), got {tuple(c2w.shape)}")
        return c2w

    @classmethod
    def _camera_to_world_numpy(cls, camera: Cameras) -> np.ndarray:
        c2w = cls._to_homogeneous_c2w(camera.camera_to_worlds).detach().cpu().numpy()
        return c2w.astype(np.float64, copy=False)

    @staticmethod
    def _viser_pose(c2w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        rotation = vtf.SO3.from_matrix(c2w[:3, :3])
        rotation = rotation @ vtf.SO3.from_x_radians(np.pi)
        position = c2w[:3, 3] * VISER_NERFSTUDIO_SCALE_RATIO
        return position, rotation.wxyz

    @classmethod
    def _camera_fov_aspect(cls, camera: Cameras) -> Tuple[float, float]:
        height = max(cls._scalar(camera.height), 1.0)
        width = max(cls._scalar(camera.width), 1.0)
        fy = max(cls._scalar(camera.fy), 1e-6)
        fov = float(2.0 * np.arctan(height / (2.0 * fy)))
        aspect = float(width / height)
        return fov, aspect

    def _frustum_image(self, train_dataset: InputDataset, idx: int, total_cameras: int) -> Optional[np.ndarray]:
        if len(train_dataset) != total_cameras or idx >= len(train_dataset):
            return None
        try:
            image = train_dataset[idx]["image"][..., :3].detach().clamp(0.0, 1.0)
            image_uint8 = (image * 255).to(torch.uint8).permute(2, 0, 1)

            # torchvision can be slow to import, so keep it lazy like the base viewer.
            import torchvision

            image_uint8 = torchvision.transforms.functional.resize(image_uint8, 100, antialias=None)  # type: ignore
            return image_uint8.permute(1, 2, 0).cpu().numpy()
        except Exception as exc:
            print(f"[WARN] Failed to build viewer frustum image for camera {idx}: {exc}")
            return None

    @staticmethod
    def _camera_list(all_cameras) -> list[Cameras]:
        if isinstance(all_cameras, Cameras):
            return [all_cameras[i] for i in range(len(all_cameras))]
        return list(all_cameras)

    def _scene_api(self):
        """Return the scene API for both supported Viser server layouts."""
        return getattr(self.viser_server, "scene", self.viser_server)

    @classmethod
    def _optimizer_c2ws(cls, camera_optimizer: GS2CICameraOptimizer) -> Dict[int, np.ndarray]:
        if camera_optimizer.all_cameras is None:
            return {}

        cameras = cls._camera_list(camera_optimizer.all_cameras)
        if not cameras:
            return {}

        adjusted = camera_optimizer.apply_to_camera(cameras[0], "uniform")
        c2ws = torch.stack(
            [cls._to_homogeneous_c2w(camera.camera_to_worlds) for camera in adjusted],
            dim=0,
        )

        return {idx: c2ws[idx].detach().cpu().numpy() for idx in range(c2ws.shape[0])}

    def init_scene(
        self,
        train_dataset: InputDataset,
        train_state: Literal["training", "paused", "completed"],
        eval_dataset: Optional[InputDataset] = None,
    ) -> None:
        """Draw all selected GS2CI base cameras instead of the single measurement image."""
        del eval_dataset

        self.camera_handles: Dict[int, viser.CameraFrustumHandle] = {}
        self.original_c2w: Dict[int, np.ndarray] = {}

        total_cameras = len(train_dataset.cameras)
        camera_indices = self._pick_drawn_image_idxs(total_cameras)
        for idx in camera_indices:
            idx = int(idx)
            camera = train_dataset.cameras[idx]
            c2w = self._camera_to_world_numpy(camera)
            position, wxyz = self._viser_pose(c2w)
            fov, aspect = self._camera_fov_aspect(camera)

            camera_handle = self._scene_api().add_camera_frustum(
                name=f"/cameras/camera_{idx:05d}",
                fov=fov,
                scale=self.config.camera_frustum_scale,
                aspect=aspect,
                image=self._frustum_image(train_dataset, idx, total_cameras),
                wxyz=wxyz,
                position=position,
            )

            @camera_handle.on_click
            def _(event: viser.SceneNodePointerEvent[viser.CameraFrustumHandle]) -> None:
                with event.client.atomic():
                    event.client.camera.position = event.target.position
                    event.client.camera.wxyz = event.target.wxyz

            self.camera_handles[idx] = camera_handle
            self.original_c2w[idx] = c2w

        self.train_state = train_state
        self.train_util = 0.9
        self.update_camera_poses()

    def update_camera_poses(self):
        """Update displayed frustums using GS2CI's learned pose_adjustment."""
        assert self.camera_handles is not None

        camera_optimizer = getattr(self.pipeline.model, "camera_optimizer", None)
        if camera_optimizer is None and hasattr(self.pipeline.datamanager, "train_camera_optimizer"):
            camera_optimizer = self.pipeline.datamanager.train_camera_optimizer
        if camera_optimizer is None:
            return
        if not isinstance(camera_optimizer, GS2CICameraOptimizer):
            return super().update_camera_poses()

        with torch.no_grad():
            optimized_c2ws = self._optimizer_c2ws(camera_optimizer)

        for key, camera_handle in self.camera_handles.items():
            c2w = optimized_c2ws.get(int(key), self.original_c2w.get(int(key)))
            if c2w is None:
                continue
            position, wxyz = self._viser_pose(c2w)
            camera_handle.position = position
            camera_handle.wxyz = wxyz
