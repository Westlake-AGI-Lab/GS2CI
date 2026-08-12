"""Image restoration pipeline for the official GS2CI training path."""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from time import time
from typing import Dict, List, Literal, Optional, Type

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

import cv2
import numpy as np
import torch
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn

from nerfstudio.cameras.cameras import Cameras
from nerfstudio.data.datamanagers.base_datamanager import VanillaDataManager
from nerfstudio.data.datamanagers.full_images_datamanager import FullImageDatamanager
from nerfstudio.data.datamanagers.parallel_datamanager import ParallelDataManager
from nerfstudio.pipelines.base_pipeline import VanillaPipeline, VanillaPipelineConfig
from nerfstudio.utils import profiler
from nerfstudio.utils.writer import to8b

from gs2ci.gs2ci_model import GS2CIModel


@dataclass
class ImageRestorationPipelineConfig(VanillaPipelineConfig):
    """Image restoration pipeline config."""

    _target: Type = field(default_factory=lambda: ImageRestorationPipeline)
    """The target class to be instantiated."""

    eval_render_start_end: bool = False
    """Whether to render and save the starting and ending virtual sharp images in eval."""

    eval_render_estimated: bool = False
    """Whether to render the estimated degraded images with the learned trajectory in eval."""


class ImageRestorationPipeline(VanillaPipeline):
    """GS2CI pipeline with optional official 2DVFM fine-stage supervision."""

    config: ImageRestorationPipelineConfig

    def __init__(
        self,
        config: ImageRestorationPipelineConfig,
        device: str = "cpu",
        test_mode: Literal["test", "val", "inference"] = "val",
        world_size: int = 1,
        local_rank: int = 0,
        grad_scaler: Optional[torch.cuda.amp.GradScaler] = None,
    ):
        super().__init__(config, device, test_mode, world_size, local_rank, grad_scaler)

        if hasattr(self, "model") and hasattr(self, "datamanager"):
            train_cameras = self.datamanager.train_dataset.cameras
            if train_cameras is not None and len(train_cameras) > 0:
                self.model.set_cameras(train_cameras)
                print(f"[INFO] Set {len(train_cameras)} cameras from datamanager to model")

        # DiFix is loaded lazily so the coarse stage never allocates the model.
        self.difix3d_processor = None
        self.dists_loss_fn = None
        self.difix3d_views: List[Dict] = []
        self._difix3d_initialized = False
        self.difix3d_save_dir: Optional[Path] = None
        self._pose_frozen = False
        selection_seed = int(self.model.config.difix3d_view_selection_seed)
        self._difix3d_selection_rngs = (
            {
                "interp": random.Random(selection_seed),
                "extrap": random.Random(selection_seed + 1),
            }
            if selection_seed >= 0
            else None
        )
        self._difix3d_selection_counts: Dict[str, int] = {}

    def set_base_dir(self, base_dir: Path) -> None:
        """Set the output directory used for saved 2DVFM pseudo views."""
        self.difix3d_save_dir = base_dir / "difix3d_images"
        self.difix3d_save_dir.mkdir(parents=True, exist_ok=True)

    def _init_difix3d(self) -> None:
        """Lazily initialize DiFix and the DISTS loss module."""
        if self._difix3d_initialized:
            return
        self._difix3d_initialized = True

        cfg = self.model.config
        seed = int(os.environ.get("NERFSTUDIO_SEED", 42))
        print("[DiFix3D] Initializing DiFix3D processor and DISTS loss...")

        from gs2ci.difix3d_processor import DiFix3DProcessor

        self.difix3d_processor = DiFix3DProcessor(
            model_name=cfg.difix3d_model_name,
            device=str(self.device),
            seed=seed,
        )
        if not self.difix3d_processor.enabled:
            raise RuntimeError(
                "[DiFix3D] Failed to load the fine-stage model. Check the "
                "diffusers, transformers, and peft installations."
            )

        from gs2ci.pection_loss import VGG16DISTSLoss

        self.dists_loss_fn = VGG16DISTSLoss(device=str(self.device))
        print("[DiFix3D] Initialization complete.")

    def _get_difix3d_timesteps(self) -> List[int]:
        raw = str(self.model.config.difix3d_timesteps).strip()
        if not raw:
            return [400]
        return [int(part.strip()) for part in raw.split(",") if part.strip()]

    @staticmethod
    def _parse_float_list(raw: str, default: List[float]) -> List[float]:
        text = str(raw).strip()
        if not text:
            return default
        values = [float(part.strip()) for part in text.split(",") if part.strip()]
        return values if values else default

    @staticmethod
    def _to_homogeneous(pose: torch.Tensor) -> torch.Tensor:
        """Convert a 3x4 or 4x4 camera pose to a 4x4 matrix."""
        if pose.dim() > 2:
            pose = pose.squeeze()
        if pose.shape[-2:] == (4, 4):
            return pose
        homogeneous = torch.eye(4, device=pose.device, dtype=pose.dtype)
        homogeneous[:3, :4] = pose
        return homogeneous

    @staticmethod
    def _se3_interpolate(
        pose1_4x4: torch.Tensor,
        pose2_4x4: torch.Tensor,
        t: float = 0.5,
    ) -> torch.Tensor:
        """Interpolate two poses using SLERP for rotation and LERP for translation."""
        rotation1, translation1 = pose1_4x4[:3, :3], pose1_4x4[:3, 3]
        rotation2, translation2 = pose2_4x4[:3, :3], pose2_4x4[:3, 3]
        translation = (1 - t) * translation1 + t * translation2

        relative_rotation = torch.matmul(rotation2, rotation1.T)
        trace = torch.trace(relative_rotation)
        theta = torch.acos(torch.clamp((trace - 1) / 2, -1.0, 1.0))
        if theta.abs() < 1e-6:
            rotation = rotation1
        else:
            axis = torch.stack(
                [
                    relative_rotation[2, 1] - relative_rotation[1, 2],
                    relative_rotation[0, 2] - relative_rotation[2, 0],
                    relative_rotation[1, 0] - relative_rotation[0, 1],
                ]
            ) / (2 * torch.sin(theta))
            skew = torch.zeros(3, 3, device=axis.device, dtype=axis.dtype)
            skew[0, 1], skew[0, 2] = -axis[2], axis[1]
            skew[1, 0], skew[1, 2] = axis[2], -axis[0]
            skew[2, 0], skew[2, 1] = -axis[1], axis[0]
            theta_t = t * theta
            relative_interp = (
                torch.eye(3, device=axis.device, dtype=axis.dtype)
                + torch.sin(theta_t) * skew
                + (1 - torch.cos(theta_t)) * torch.matmul(skew, skew)
            )
            rotation = torch.matmul(relative_interp, rotation1)

        pose = torch.eye(4, device=pose1_4x4.device, dtype=pose1_4x4.dtype)
        pose[:3, :3] = rotation
        pose[:3, 3] = translation
        return pose

    @classmethod
    def _trainer_style_extrapolate(
        cls,
        pose_from_4x4: torch.Tensor,
        pose_to_4x4: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        """Extrapolate with the same relative-pose rule used for trajectory rendering."""
        nearest_int = int(round(scale))
        if abs(scale - nearest_int) > 1e-6:
            return cls._se3_interpolate(pose_from_4x4, pose_to_4x4, t=1.0 + scale)

        transform = torch.matmul(pose_to_4x4, torch.inverse(pose_from_4x4))
        extrapolated = pose_to_4x4
        for _ in range(max(nearest_int, 1)):
            extrapolated = torch.matmul(transform, extrapolated)
        return extrapolated

    def _generate_novel_view_poses(self, virtual_cameras: List[Cameras]):
        """Generate both interpolated and extrapolated 2DVFM camera poses."""
        cameras = virtual_cameras[: self.model.config.num_base_cameras]
        poses = [self._to_homogeneous(camera.camera_to_worlds) for camera in cameras]
        novel_poses = []

        cfg = self.model.config
        random_interp_count = int(cfg.difix3d_random_interp_count)
        random_extrap_count = int(cfg.difix3d_random_extrap_count)
        if random_interp_count < 0 or random_extrap_count < 0:
            raise ValueError("DiFix random pseudo-view counts must be non-negative")
        location_rng = random.Random(int(cfg.difix3d_random_view_seed))

        def uniform_open_unit() -> float:
            # random() is in [0,1); the clamp makes the documented open interval
            # explicit even for the measure-zero endpoint draw.
            return min(max(location_rng.random(), 1e-6), 1.0 - 1e-6)

        interp_fractions = self._parse_float_list(cfg.difix3d_interp_fractions, [0.5])
        extrap_scales = self._parse_float_list(cfg.difix3d_extrap_scales, [1.0])
        if any(not 0.0 < fraction < 1.0 for fraction in interp_fractions):
            raise ValueError("DiFix interpolation fractions must satisfy 0 < fraction < 1")
        if any(scale <= 0.0 for scale in extrap_scales):
            raise ValueError("DiFix extrapolation scales must be positive")
        if cfg.difix3d_extrap_within_full_step and any(
            scale > 1.0 for scale in extrap_scales
        ):
            raise ValueError("Within-full-step extrapolation scales must not exceed 1")
        if (random_interp_count > 0 and cfg.difix3d_interp_sampling_weights.strip()) or (
            random_extrap_count > 0 and cfg.difix3d_extrap_sampling_weights.strip()
        ):
            raise ValueError("Fixed-position sampling weights cannot be combined with random positions")

        def parse_weights(specification: str, count: int, label: str) -> List[float]:
            if not specification.strip():
                return [1.0] * count
            weights = self._parse_float_list(specification, [])
            if len(weights) != count or any(
                not np.isfinite(weight) or weight <= 0.0 for weight in weights
            ):
                raise ValueError(
                    f"DiFix {label} weights must contain {count} finite positive values"
                )
            return weights

        interp_weights = parse_weights(
            cfg.difix3d_interp_sampling_weights, len(interp_fractions), "interpolation"
        )
        extrap_weights = parse_weights(
            cfg.difix3d_extrap_sampling_weights, len(extrap_scales), "extrapolation"
        )

        for index in range(len(poses) - 1):
            fractions = (
                [(uniform_open_unit(), 1.0) for _ in range(random_interp_count)]
                if random_interp_count > 0
                else list(zip(interp_fractions, interp_weights))
            )
            for fraction, sampling_weight in fractions:
                pose = self._se3_interpolate(poses[index], poses[index + 1], t=fraction)
                reference_index = index if fraction <= 0.5 else index + 1
                novel_poses.append(
                    (
                        pose,
                        cameras[reference_index],
                        reference_index,
                        "interp",
                        float(fraction),
                        float(sampling_weight),
                    )
                )

        if len(poses) >= 2:
            left_scales = (
                [(uniform_open_unit(), 1.0) for _ in range(random_extrap_count)]
                if random_extrap_count > 0
                else list(zip(extrap_scales, extrap_weights))
            )
            for scale, sampling_weight in left_scales:
                if random_extrap_count > 0 or cfg.difix3d_extrap_within_full_step:
                    full_step = self._trainer_style_extrapolate(poses[1], poses[0], 1.0)
                    pose = self._se3_interpolate(poses[0], full_step, t=scale)
                else:
                    pose = self._trainer_style_extrapolate(poses[1], poses[0], scale)
                novel_poses.append(
                    (pose, cameras[0], 0, "extrap", float(scale), float(sampling_weight))
                )

            last = len(poses) - 1
            right_scales = (
                [(uniform_open_unit(), 1.0) for _ in range(random_extrap_count)]
                if random_extrap_count > 0
                else list(zip(extrap_scales, extrap_weights))
            )
            for scale, sampling_weight in right_scales:
                if random_extrap_count > 0 or cfg.difix3d_extrap_within_full_step:
                    full_step = self._trainer_style_extrapolate(poses[-2], poses[-1], 1.0)
                    pose = self._se3_interpolate(poses[-1], full_step, t=scale)
                else:
                    pose = self._trainer_style_extrapolate(poses[-2], poses[-1], scale)
                novel_poses.append(
                    (
                        pose,
                        cameras[-1],
                        last,
                        "extrap",
                        float(scale),
                        float(sampling_weight),
                    )
                )

        return novel_poses

    @staticmethod
    def _create_camera_from_pose(pose_4x4: torch.Tensor, ref_camera: Cameras) -> Cameras:
        """Create a camera at a novel pose using the reference camera intrinsics."""
        return Cameras(
            camera_to_worlds=pose_4x4.unsqueeze(0),
            fx=ref_camera.fx,
            fy=ref_camera.fy,
            cx=ref_camera.cx,
            cy=ref_camera.cy,
            width=ref_camera.width,
            height=ref_camera.height,
            distortion_params=ref_camera.distortion_params,
            camera_type=ref_camera.camera_type,
            times=ref_camera.times,
            metadata=ref_camera.metadata,
        )

    @torch.no_grad()
    def _generate_difix3d_pseudo_views(self, step: int) -> None:
        """Refresh all interpolated and extrapolated 2DVFM pseudo targets."""
        if self.difix3d_processor is None or not self.difix3d_processor.enabled:
            return

        cfg = self.model.config
        virtual_cameras = self.model.camera_optimizer.apply_to_camera(
            self.datamanager.train_dataset.cameras[0:1].to(self.device), "uniform"
        )
        if len(virtual_cameras) < 2:
            train_cameras = self.datamanager.train_dataset.cameras
            virtual_cameras = [
                train_cameras[index : index + 1].to(self.device)
                for index in range(min(cfg.num_base_cameras, len(train_cameras)))
            ]
        else:
            virtual_cameras = virtual_cameras[: cfg.num_base_cameras]

        novel_poses = self._generate_novel_view_poses(virtual_cameras)
        if not novel_poses:
            print("[DiFix3D] No novel poses could be generated; skipping this refresh.")
            return

        step_save_dir = None
        if self.difix3d_save_dir is not None:
            step_save_dir = self.difix3d_save_dir / f"step_{step:06d}"
            step_save_dir.mkdir(parents=True, exist_ok=True)

        was_training = self.model.training
        saved_info = getattr(self.model, "info", None)
        self.model.eval()
        new_views: List[Dict] = []
        try:
            # The official reference for each novel view is the nearest base render.
            base_renders: Dict[int, torch.Tensor] = {}
            for camera_index, camera in enumerate(virtual_cameras):
                base_camera = self._create_camera_from_pose(
                    self._to_homogeneous(camera.camera_to_worlds).to(self.device), camera
                )
                output = self.model.get_outputs_for_camera(base_camera, mode="rendering")
                rgb = output["rgb"]
                if rgb.dim() == 4:
                    rgb = rgb.squeeze(0)
                base_renders[camera_index] = rgb.detach()

            timesteps = self._get_difix3d_timesteps()
            for index, (
                pose,
                ref_camera,
                ref_index,
                view_type,
                position,
                sampling_weight,
            ) in enumerate(
                novel_poses
            ):
                novel_camera = self._create_camera_from_pose(pose.to(self.device), ref_camera)
                output = self.model.get_outputs_for_camera(novel_camera, mode="rendering")
                rendered = output["rgb"]
                if rendered.dim() == 4:
                    rendered = rendered.squeeze(0)
                stored_alpha = output.get("alpha")
                if stored_alpha is not None and stored_alpha.dim() == 4:
                    stored_alpha = stored_alpha.squeeze(0)

                reference = base_renders[ref_index]
                enhanced = self.difix3d_processor.process_image(
                    rendered,
                    prompt=cfg.difix3d_prompt,
                    num_inference_steps=cfg.difix3d_num_inference_steps,
                    timesteps=timesteps,
                    guidance_scale=cfg.difix3d_guidance_scale,
                    ref_image=reference,
                )
                if step_save_dir is not None:
                    self._save_difix3d_pair(
                        step_save_dir, index, rendered, enhanced, ref_image=reference
                    )

                new_views.append(
                    {
                        "view_id": f"{view_type}_{index:02d}",
                        "pose": pose.detach().clone(),
                        "enhanced_image": enhanced.detach().clone(),
                        "fx": ref_camera.fx.clone(),
                        "fy": ref_camera.fy.clone(),
                        "cx": ref_camera.cx.clone(),
                        "cy": ref_camera.cy.clone(),
                        "width": ref_camera.width.clone(),
                        "height": ref_camera.height.clone(),
                        "distortion_params": (
                            ref_camera.distortion_params.clone()
                            if ref_camera.distortion_params is not None
                            else None
                        ),
                        "camera_type": ref_camera.camera_type.clone(),
                        "alpha_map": (
                            stored_alpha.detach().cpu() if stored_alpha is not None else None
                        ),
                        "view_type": view_type,
                        "view_position": position,
                        "sampling_weight": sampling_weight,
                    }
                )

            if step_save_dir is not None:
                interp_views_per_interval = (
                    int(cfg.difix3d_random_interp_count)
                    if int(cfg.difix3d_random_interp_count) > 0
                    else len(self._parse_float_list(cfg.difix3d_interp_fractions, [0.5]))
                )
                extrap_views_per_end = (
                    int(cfg.difix3d_random_extrap_count)
                    if int(cfg.difix3d_random_extrap_count) > 0
                    else len(self._parse_float_list(cfg.difix3d_extrap_scales, [1.0]))
                )
                num_interp_views = (len(virtual_cameras) - 1) * interp_views_per_interval
                sampling_manifest = {
                    "schema_version": 1,
                    "random_interpolation_count_per_interval": int(
                        cfg.difix3d_random_interp_count
                    ),
                    "random_extrapolation_count_per_end": int(
                        cfg.difix3d_random_extrap_count
                    ),
                    "random_view_seed": int(cfg.difix3d_random_view_seed),
                    "random_extrapolation_domain": (
                        "uniform interpolation between each end camera and the original "
                        "trainer-style full-step extrapolation"
                    ),
                    "fixed_extrapolation_semantics": (
                        "within_full_step"
                        if cfg.difix3d_extrap_within_full_step
                        else "trainer_style_scale"
                    ),
                    "view_selection_seed": int(cfg.difix3d_view_selection_seed),
                    "views": [
                        {
                            "view_id": view["view_id"],
                            "view_type": view["view_type"],
                            "position": float(view["view_position"]),
                            "sampling_weight": float(view["sampling_weight"]),
                            "interval_index": (
                                index // interp_views_per_interval
                                if view["view_type"] == "interp"
                                else None
                            ),
                            "trajectory_end": (
                                None
                                if view["view_type"] == "interp"
                                else (
                                    "left"
                                    if index < num_interp_views + extrap_views_per_end
                                    else "right"
                                )
                            ),
                        }
                        for index, view in enumerate(new_views)
                    ],
                }
                (step_save_dir / "sampling_manifest.json").write_text(
                    json.dumps(sampling_manifest, indent=2) + "\n", encoding="utf-8"
                )
        finally:
            if was_training:
                self.model.train()
            if saved_info is not None:
                self.model.info = saved_info

        self.difix3d_views = new_views
        save_message = f" (saved to {step_save_dir})" if step_save_dir else ""
        print(
            f"[DiFix3D] Step {step}: generated/refreshed "
            f"{len(new_views)} pseudo-view GTs{save_message}"
        )

    @staticmethod
    def _save_difix3d_pair(
        save_dir: Path,
        index: int,
        rendered: torch.Tensor,
        enhanced: torch.Tensor,
        ref_image: Optional[torch.Tensor] = None,
    ) -> None:
        """Save the render, base reference, enhanced target, and comparison strip."""

        def as_bgr(image: torch.Tensor) -> np.ndarray:
            array = (torch.clamp(image, 0, 1).detach().cpu().numpy() * 255).astype(np.uint8)
            return cv2.cvtColor(array, cv2.COLOR_RGB2BGR)

        label = f"view_{index:02d}"
        rendered_bgr = as_bgr(rendered)
        enhanced_bgr = as_bgr(enhanced)
        cv2.imwrite(str(save_dir / f"{label}_rendered.png"), rendered_bgr)
        cv2.imwrite(str(save_dir / f"{label}_enhanced.png"), enhanced_bgr)

        comparison = [rendered_bgr]
        if ref_image is not None:
            reference_bgr = as_bgr(ref_image)
            if reference_bgr.shape[:2] != rendered_bgr.shape[:2]:
                reference_bgr = cv2.resize(
                    reference_bgr,
                    (rendered_bgr.shape[1], rendered_bgr.shape[0]),
                    interpolation=cv2.INTER_AREA,
                )
            cv2.imwrite(str(save_dir / f"{label}_ref.png"), reference_bgr)
            comparison.append(reference_bgr)
        comparison.append(enhanced_bgr)
        cv2.imwrite(str(save_dir / f"{label}_comparison.png"), np.concatenate(comparison, axis=1))

    def _select_difix3d_views(self, views: List[Dict], count: int) -> List[Dict]:
        """Sample pseudo views without replacement using optional position weights."""
        if not views:
            return []
        if count <= 0 or count >= len(views):
            return list(views)
        view_type = str(views[0].get("view_type", ""))
        weights = [float(view.get("sampling_weight", 1.0)) for view in views]
        if self._difix3d_selection_rngs is None and all(
            weight == weights[0] for weight in weights
        ):
            # Preserve the original selection path exactly unless an isolated
            # selector or nonuniform weights are explicitly requested.
            return random.sample(views, count)
        rng = (
            self._difix3d_selection_rngs.get(view_type)
            if self._difix3d_selection_rngs is not None
            else random
        )
        if rng is None:
            raise RuntimeError(f"Missing DiFix selection RNG for view type {view_type!r}")
        remaining = list(views)
        selected = []
        for _ in range(count):
            weights = [float(view.get("sampling_weight", 1.0)) for view in remaining]
            if any(not np.isfinite(weight) or weight <= 0.0 for weight in weights):
                raise RuntimeError("DiFix pseudo-view sampling weights must be finite and positive")
            chosen_index = rng.choices(range(len(remaining)), weights=weights, k=1)[0]
            chosen = remaining.pop(chosen_index)
            selected.append(chosen)
            view_id = str(chosen.get("view_id", "unknown"))
            self._difix3d_selection_counts[view_id] = (
                self._difix3d_selection_counts.get(view_id, 0) + 1
            )
        return selected

    def _write_difix3d_selection_counts(self, step: int) -> None:
        """Persist deterministic selector usage for controlled sampling experiments."""
        if self.difix3d_save_dir is None:
            return
        document = {
            "schema_version": 1,
            "through_step": int(step),
            "selection_seed": int(self.model.config.difix3d_view_selection_seed),
            "counts": dict(sorted(self._difix3d_selection_counts.items())),
        }
        output = self.difix3d_save_dir / "selection_counts.json"
        temporary = output.with_suffix(".tmp")
        temporary.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, output)

    @staticmethod
    def _format_difix3d_loss_key(
        base_key: str, sample: Dict, local_index: int, count: int
    ) -> str:
        if count <= 1:
            return base_key
        view_id = str(sample.get("view_id", local_index))
        safe_id = "".join(character if character.isalnum() else "_" for character in view_id)
        return f"{base_key}_{safe_id}"

    def _compute_visibility_confidence(
        self,
        sample: Dict,
        current_alpha: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """Compute the official soft visibility mask from stored/current alpha minima."""
        cfg = self.model.config
        if not cfg.difix3d_visibility_confidence:
            return None

        stored_alpha = sample.get("alpha_map")
        if stored_alpha is None and current_alpha is None:
            raise RuntimeError("Visibility-aware fine training requires an alpha render")

        def canonicalize(alpha: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if alpha is None:
                return None
            alpha = alpha.to(self.device).float()
            if alpha.dim() == 2:
                alpha = alpha.unsqueeze(-1)
            if alpha.dim() == 3:
                alpha = alpha.unsqueeze(0)
            return alpha

        stored = canonicalize(stored_alpha)
        current = canonicalize(current_alpha)
        if stored is not None and current is not None:
            alpha = torch.minimum(stored, current)
        else:
            alpha = stored if stored is not None else current
        assert alpha is not None

        softness = max(float(cfg.difix3d_visibility_softness), 1e-6)
        min_weight = float(cfg.difix3d_visibility_min_weight)
        weight = torch.sigmoid(
            (alpha - float(cfg.difix3d_visibility_threshold)) / softness
        )
        weight = weight * (1.0 - min_weight) + min_weight
        return weight.clamp(0.0, 1.0)

    def _compute_single_view_loss(self, sample: Dict) -> Dict[str, torch.Tensor]:
        """Re-render one pseudo view and compute visibility-aware L1 plus DISTS."""
        camera = Cameras(
            camera_to_worlds=sample["pose"].unsqueeze(0).to(self.device),
            fx=sample["fx"].to(self.device),
            fy=sample["fy"].to(self.device),
            cx=sample["cx"].to(self.device),
            cy=sample["cy"].to(self.device),
            width=sample["width"].to(self.device),
            height=sample["height"].to(self.device),
            distortion_params=(
                sample["distortion_params"].to(self.device)
                if sample["distortion_params"] is not None
                else None
            ),
            camera_type=sample["camera_type"].to(self.device),
        )
        render = self.model.render_for_distillation(camera, return_aux=True)
        rendered_rgb = render["rgb"]
        current_alpha = render["alpha"]

        target = sample["enhanced_image"].to(self.device)
        if target.dim() == 3:
            target = target.unsqueeze(0)

        visibility = self._compute_visibility_confidence(sample, current_alpha)
        if visibility is None:
            l1_loss = torch.abs(rendered_rgb - target).mean()
        else:
            valid_elements = (visibility.sum() * rendered_rgb.shape[-1]).clamp_min(1.0)
            l1_loss = (visibility * torch.abs(rendered_rgb - target)).sum() / valid_elements
        dists_loss = self.dists_loss_fn(rendered_rgb, target)
        return {"l1": l1_loss, "dists": dists_loss}

    def _compute_difix3d_distillation_loss(self) -> Dict[str, torch.Tensor]:
        """Compute the official interpolation and extrapolation pseudo-view losses."""
        cfg = self.model.config
        losses: Dict[str, torch.Tensor] = {}

        def add_group(
            base_key: str,
            view_type: str,
            views_per_step: int,
            l1_weight: float,
            dists_weight: float,
            group_weight: float,
        ) -> None:
            views = [view for view in self.difix3d_views if view["view_type"] == view_type]
            selected = self._select_difix3d_views(views, int(views_per_step))
            if not selected or group_weight <= 0:
                return
            per_view_weight = group_weight / len(selected)
            for local_index, sample in enumerate(selected):
                components = self._compute_single_view_loss(sample)
                key = self._format_difix3d_loss_key(
                    base_key, sample, local_index, len(selected)
                )
                losses[key] = per_view_weight * (
                    l1_weight * components["l1"] + dists_weight * components["dists"]
                )

        add_group(
            "difix3d_interp_loss",
            "interp",
            cfg.difix3d_interp_views_per_step,
            cfg.difix3d_l1_weight,
            cfg.difix3d_dists_weight,
            cfg.difix3d_loss_weight,
        )
        add_group(
            "difix3d_extrap_loss",
            "extrap",
            cfg.difix3d_extrap_views_per_step,
            cfg.difix3d_extrap_l1_weight,
            cfg.difix3d_extrap_dists_weight,
            cfg.difix3d_extrap_loss_weight,
        )
        return losses

    def _freeze_camera_pose(self) -> None:
        """Freeze camera poses throughout the official fine stage."""
        if self._pose_frozen:
            return
        for parameter in self.model.camera_optimizer.parameters():
            parameter.requires_grad_(False)
        self._pose_frozen = True
        print("[DiFix3D] Camera pose frozen.")

    def _unfreeze_camera_pose(self) -> None:
        """Restore camera-pose gradients after the configured fine-stage range."""
        if not self._pose_frozen:
            return
        for parameter in self.model.camera_optimizer.parameters():
            parameter.requires_grad_(True)
        self._pose_frozen = False
        print("[DiFix3D] Camera pose unfrozen.")

    @profiler.time_function
    def get_train_loss_dict(self, step: int):
        """Add official visibility-aware 2DVFM supervision in the fine stage."""
        cfg = self.model.config
        in_difix_range = step >= cfg.difix3d_start_step

        if cfg.enable_difix3d:
            if in_difix_range:
                self._freeze_camera_pose()
            else:
                self._unfreeze_camera_pose()

        model_outputs, loss_dict, metrics_dict = super().get_train_loss_dict(step)
        if cfg.enable_difix3d and in_difix_range:
            if not self._difix3d_initialized:
                self._init_difix3d()
            if not self.difix3d_views or step % cfg.difix3d_interval == 0:
                self._generate_difix3d_pseudo_views(step)
            if self.difix3d_views:
                loss_dict.update(self._compute_difix3d_distillation_loss())
                if cfg.difix3d_view_selection_seed >= 0 and (
                    step % 100 == 99 or step == cfg.difix3d_start_step
                ):
                    self._write_difix3d_selection_counts(step)

        return model_outputs, loss_dict, metrics_dict

    @profiler.time_function
    def get_average_eval_image_metrics(
        self,
        step: Optional[int] = None,
        output_path: Optional[Path] = None,
        get_std: bool = False,
    ):
        """Evaluate all images and optionally save rendered outputs."""
        self.eval()
        metrics_dict_list = []
        render_list = ["mid"]
        if self.config.eval_render_start_end:
            render_list += ["start", "end"]
        if self.config.eval_render_estimated:
            render_list += ["uniform"]
        assert isinstance(
            self.datamanager,
            (VanillaDataManager, ParallelDataManager, FullImageDatamanager),
        )
        num_images = len(self.datamanager.fixed_indices_eval_dataloader)
        with Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TimeElapsedColumn(),
            MofNCompleteColumn(),
            transient=True,
        ) as progress:
            task = progress.add_task("[green]Evaluating all eval images...", total=num_images)
            for camera, batch in self.datamanager.fixed_indices_eval_dataloader:
                inner_start = time()
                image_idx = batch["image_idx"]
                images_dict = {
                    f"{image_idx:04}_input": batch["degraded"][:, :, :3],
                    f"{image_idx:04}_gt": batch["image"][:, :, :3],
                }
                if isinstance(self.model, GS2CIModel):
                    for mode in render_list:
                        outputs = self.model.get_outputs_for_camera(camera, mode=mode)
                        for key, value in outputs.items():
                            if mode == "uniform":
                                filename = f"{image_idx:04}_estimated"
                            else:
                                filename = f"{image_idx:04}_{key}_{mode}"
                            if "rgb" in key:
                                images_dict[filename] = value
                            if "depth" in key and mode != "uniform":
                                images_dict[filename] = value
                        if mode == "mid":
                            metrics_dict, _ = self.model.get_image_metrics_and_images(outputs, batch)
                else:
                    outputs = self.model.get_outputs_for_camera(camera)
                    metrics_dict, images_dict = self.model.get_image_metrics_and_images(outputs, batch)

                if output_path is not None:
                    image_dir = output_path / f"{step:06}"
                    image_dir.mkdir(parents=True, exist_ok=True)
                    for filename, data in images_dict.items():
                        data = data.detach().cpu()
                        is_u8_image = any(
                            tag in filename for tag in ["rgb", "input", "gt", "estimated", "mask"]
                        )
                        if is_u8_image:
                            path = str((image_dir / f"{filename}.png").resolve())
                            cv2.imwrite(path, cv2.cvtColor(to8b(data).numpy(), cv2.COLOR_RGB2BGR))
                        else:
                            path = str((image_dir / f"{filename}.exr").resolve())
                            cv2.imwrite(path, data.numpy())

                assert "num_rays_per_sec" not in metrics_dict
                height, width = camera.height, camera.width
                num_rays = height * width
                metrics_dict["num_rays_per_sec"] = (num_rays / (time() - inner_start)).item()
                assert "fps" not in metrics_dict
                metrics_dict["fps"] = (
                    metrics_dict["num_rays_per_sec"] / (height * width)
                ).item()
                metrics_dict_list.append(metrics_dict)
                progress.advance(task)

        metrics_dict = {}
        for key in metrics_dict_list[0].keys():
            values = torch.tensor([metrics[key] for metrics in metrics_dict_list])
            if get_std:
                key_std, key_mean = torch.std_mean(values)
                metrics_dict[key] = float(key_mean)
                metrics_dict[f"{key}_std"] = float(key_std)
            else:
                metrics_dict[key] = float(torch.mean(values))
        self.train()
        return metrics_dict
