"""
GS2CI model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Literal, Optional, Type, Union

import torch
import numpy as np
import tyro
from PIL import Image

from gsplat.strategy import DefaultStrategy, MCMCStrategy
from gs2ci.gs2ci_strategy import GS2CIDefaultStrategy

try:
    from gsplat.rendering import rasterization
except ImportError:
    print("Please install gsplat>=1.0.0")

from nerfstudio.cameras.cameras import Cameras
from nerfstudio.data.scene_box import OrientedBox
from nerfstudio.models.splatfacto import SplatfactoModel, SplatfactoModelConfig

from gs2ci.gs2ci_camera_optimizer import (
    GS2CICameraOptimizer,
    GS2CICameraOptimizerConfig,
    TrajSamplingMode,
)
from nerfstudio.utils.misc import torch_compile

@torch_compile()
def get_viewmat(optimized_camera_to_world):
    """
    function that converts c2w to gsplat world2camera matrix, using compile for some speed

    Args:
        optimized_camera_to_world: Camera to world matrix, can be shape [4, 4] or [B, 4, 4]

    Returns:
        viewmat: World to camera matrix in gsplat convention, always with batch dimension [B, 4, 4]
    """
    if optimized_camera_to_world.dim() == 2:
        optimized_camera_to_world = optimized_camera_to_world.unsqueeze(0)

    R = optimized_camera_to_world[:, :3, :3]  # B x 3 x 3
    T = optimized_camera_to_world[:, :3, 3:4]  # B x 3 x 1
    # flip the z and y axes to align with gsplat conventions
    R = R * torch.tensor([[[1, -1, -1]]], device=R.device, dtype=R.dtype)
    # analytic matrix inverse to get world2camera matrix
    R_inv = R.transpose(1, 2)
    T_inv = -torch.bmm(R_inv, T)
    viewmat = torch.zeros(R.shape[0], 4, 4, device=R.device, dtype=R.dtype)
    viewmat[:, 3, 3] = 1.0  # homogenous
    viewmat[:, :3, :3] = R_inv
    viewmat[:, :3, 3:4] = T_inv

    return viewmat

@dataclass
class GS2CIModelConfig(SplatfactoModelConfig):
    """GS2CI Model config"""

    _target: Type = field(default_factory=lambda: GS2CIModel)
    """The target class to be instantiated."""

    rasterize_mode: tyro.conf.Suppress[Literal["classic"]] = "classic"

    camera_optimizer: GS2CICameraOptimizerConfig = field(default_factory=GS2CICameraOptimizerConfig)
    """Config of the camera optimizer to use"""

    background_color: Literal["white"] = "white"
    """The official SCI objective uses a fixed white background."""

    # These switches are public only so the paper's controlled baselines and
    # ablations can be reproduced. Their defaults retain the official Ours path.
    strategy: Literal["default", "mcmc"] = "default"
    random_init: bool = False
    num_random: int = 50000
    random_scale: float = 10.0
    random_opacity: float = 0.1
    max_gs_num: int = 1_000_000
    noise_lr: float = 5e5
    mcmc_opacity_reg: float = 0.0
    mcmc_scale_reg: float = 0.0

    opacity_reg_weight: float = 0.01
    """Mean-opacity regularization used by the GS2CI coarse stage."""

    gs2ci_density_control: Literal["oscar", "original_3dgs", "revisiting_adc"] = "oscar"
    """Density-control family used by Ours and the three Gaussian baselines."""

    oscar_use_opacity_knn: bool = True
    """Use OSCAR's opacity-neighborhood split rule."""

    oscar_use_gaussian_cap: bool = True
    """Freeze the Gaussian count at ``max_gaussians_step_threshold``."""

    oscar_use_revised_opacity: bool = True
    """Use transmittance-preserving opacity redistribution."""

    oscar_use_opacity_reset: bool = True
    """Keep the standard periodic opacity reset enabled."""

    cull_alpha_thresh: float = 5e-3
    """Threshold for alpha to cull gaussians. Default: 0.1 in splatfacto, 0.005 in splatfacto-big."""

    densify_grad_thresh: float = 4e-4
    """Fixed image-plane gradient threshold used for densification, independent of the number of base cameras."""

    use_absgrad: tyro.conf.Suppress[bool] = False
    """Use the signed projected-mean gradient employed by GS2CI densification."""

    resolution_schedule: int = 3000
    """training starts at 1/d resolution, every n steps this is doubled.
    Default: 250. Use 3000 with high resolution images (e.g. higher than 1920x1080).
    """

    num_downscales: int = 0
    """at the beginning, resolution is 1/2^d, where d is this number. Default: 0. Use 2 with high resolution images."""

    ssim_lambda: float = 0.1
    """Weight of the SSIM term in the SCI measurement reconstruction loss."""

    mask_path: Optional[str] = None
    """Path to the mask npy file for Snapshot compressive imaging. The mask should have shape (num_img, H, W)."""

    c2f_max_lowpass: float = 300.0
    """Maximum value for low-pass filter (eps2d) in coarse-to-fine optimization. Set to -1.0 to disable limiting."""

    c2f_every_step: Optional[int] = 1000
    """How often to update the eps2d value in iterations. If None, will use the same value as refine_every."""

    num_base_cameras: int = 8
    """Number of base cameras used for SCI measurement."""

    enable_difix3d: bool = False
    """Whether to enable DiFix3D pseudo-view GT distillation during training."""

    difix3d_start_step: int = 20000
    """Training step at which to start DiFix3D pseudo-view generation and distillation."""

    difix3d_interval: int = 100000000
    """How often (in steps) to generate new pseudo-views with DiFix3D after start_step."""

    difix3d_loss_weight: float = 0.006
    """Weight for the DiFix3D distillation loss (applied to interpolated views)."""

    difix3d_dists_weight: float = 0.01
    """Weight for the DISTS perceptual loss component (applied to interpolated views)."""

    difix3d_l1_weight: float = 0.8
    """Weight for the L1 loss component (applied to interpolated views)."""

    difix3d_extrap_loss_weight: float = 0.006
    """Weight for the DiFix3D distillation loss (applied to extrapolated views)."""

    difix3d_extrap_dists_weight: float = 0.01
    """Weight for the DISTS perceptual loss component (applied to extrapolated views)."""

    difix3d_extrap_l1_weight: float = 0.8
    """Weight for the L1 loss component (applied to extrapolated views)."""

    difix3d_interp_views_per_step: int = 1
    """Number of interpolation pseudo views sampled per fine-stage step; <=0 uses all."""

    difix3d_extrap_views_per_step: int = 1
    """Number of extrapolation pseudo views sampled per fine-stage step; <=0 uses all."""

    difix3d_model_name: str = "nvidia/difix_ref"
    """Pretrained model name or path for DiFix3D."""

    difix3d_prompt: str = "remove degradation"
    """Text prompt for DiFix3D enhancement."""

    difix3d_num_inference_steps: int = 1
    """Number of diffusion inference steps for DiFix3D."""

    difix3d_timesteps: str = "400"
    """Comma-separated DiFix3D diffusion timesteps."""

    difix3d_guidance_scale: float = 0.0
    """Classifier-free guidance scale for DiFix3D."""

    difix3d_interp_fractions: str = "0.5"
    """Comma-separated interpolation fractions between adjacent base cameras for DiFix3D pseudo views."""

    difix3d_extrap_scales: str = "1.0"
    """Comma-separated extrapolation step scales outside the first/last base cameras for DiFix3D pseudo views."""

    difix3d_extrap_within_full_step: bool = False
    """Interpret fixed extrapolation scales in [0,1] along the path to the original full-step endpoint."""

    difix3d_random_interp_count: int = 0
    """Uniformly sampled interpolation views per adjacent camera pair; 0 uses ``difix3d_interp_fractions``."""

    difix3d_random_extrap_count: int = 0
    """Uniform samples between each end camera and its original full-step extrapolation; 0 uses fixed scales."""

    difix3d_random_view_seed: int = 42
    """Dedicated seed for uniform pseudo-view locations, independent of training-view sampling."""

    difix3d_interp_sampling_weights: str = ""
    """Optional comma-separated training-sampling weights matching the fixed interpolation fractions."""

    difix3d_extrap_sampling_weights: str = ""
    """Optional comma-separated training-sampling weights matching the fixed extrapolation scales."""

    difix3d_view_selection_seed: int = -1
    """Dedicated pseudo-view selection seed; a negative value preserves the original global RNG behavior."""

    max_gaussians_step_threshold: int = 7000
    """The step number at which to fix the maximum number of Gaussians based on current count."""

    max_gaussians_limit: int = 100000000
    """The maximum number of Gaussians allowed before the threshold step."""

    difix3d_visibility_confidence: bool = True
    """Apply the visibility soft mask to the fine-stage L1 loss."""

    difix3d_visibility_threshold: float = 0.25
    difix3d_visibility_softness: float = 0.08
    difix3d_visibility_min_weight: float = 0.10

class GS2CIModel(SplatfactoModel):
    """GS2CI Model

    Args:
        config: configuration to instantiate model
    """

    config: GS2CIModelConfig
    camera_optimizer: GS2CICameraOptimizer

    def __init__(self, config: GS2CIModelConfig, **kwargs) -> None:
        self.mask = None
        self.mask_source = None

        super().__init__(config=config, **kwargs)

        if self.config.mask_path is None:
            raise ValueError("GS2CI requires --pipeline.model.mask-path to point to the SCI masks")
        self.mask = self._load_configured_mask(self.config.mask_path)
        if self.mask is None:
            raise FileNotFoundError(f"Could not load SCI masks from {self.config.mask_path}")
        self.mask = self.mask.to(next(self.parameters()).device)

    def _normalize_mask_tensor(self, mask: torch.Tensor, source: Path) -> torch.Tensor:
        mask = mask.float()
        if mask.ndim == 4:
            if mask.shape[-1] in (1, 3, 4):
                mask = mask[..., 0]
            elif mask.shape[1] in (1, 3, 4):
                mask = mask[:, 0]

        if source.suffix.lower() != ".npy" and mask.ndim == 3 and mask.shape[-1] in (1, 3, 4):
            mask = mask[..., 0]

        if mask.ndim == 3 and mask.shape[0] > 64 and mask.shape[-1] <= 64:
            print(f"[INFO] Converting mask from (H, W, N) to (N, H, W): {source}")
            mask = mask.permute(2, 0, 1)

        if mask.ndim == 2:
            mask = mask.unsqueeze(0)

        if mask.ndim != 3:
            raise ValueError(f"Mask must have shape (N,H,W), (H,W), or compatible channels. Got {tuple(mask.shape)} from {source}")

        if mask.numel() > 0 and mask.max() > 1.0:
            mask = mask / 255.0
        return mask.contiguous()

    def _load_mask_file(self, mask_path: Path) -> torch.Tensor:
        if mask_path.suffix.lower() == ".npy":
            mask = torch.from_numpy(np.load(mask_path))
        else:
            mask = torch.from_numpy(np.array(Image.open(mask_path)))
        return self._normalize_mask_tensor(mask, mask_path)

    def _load_mask_directory(self, mask_dir: Path) -> torch.Tensor:
        """Load either the public mask stack or an archived per-view mask set."""

        canonical = mask_dir / "mask.npy"
        if canonical.is_file():
            return self._load_mask_file(canonical)

        npy_files = sorted(mask_dir.glob("mask*.npy"))
        image_files = sorted(
            path
            for path in mask_dir.iterdir()
            if path.suffix.lower() in {".png", ".tif", ".tiff", ".jpg", ".jpeg"}
        )
        files = npy_files or image_files
        if not files:
            raise FileNotFoundError(f"No SCI mask files found in {mask_dir}")

        masks = []
        for path in files:
            mask = self._load_mask_file(path)
            if mask.shape[0] != 1:
                raise ValueError(
                    f"Per-view mask file should contain one mask, got {tuple(mask.shape)} from {path}"
                )
            masks.append(mask[0])
        return torch.stack(masks, dim=0)

    def _load_configured_mask(self, mask_path: str) -> Optional[torch.Tensor]:
        configured = Path(mask_path)
        if not configured.exists():
            raise FileNotFoundError(
                f"SCI mask not found at the configured public path: {configured}. "
                "The canonical scene file is masks/mask.npy."
            )
        mask = self._load_mask_directory(configured) if configured.is_dir() else self._load_mask_file(configured)
        self.mask_source = str(configured)
        print(f"[INFO] Loaded SCI mask from {configured} with shape {tuple(mask.shape)}")
        return mask

    def populate_modules(self) -> None:
        """Set up modules."""
        if self.config.opacity_reg_weight > 0 and self.config.mcmc_opacity_reg > 0:
            raise ValueError(
                "opacity_reg_weight and mcmc_opacity_reg are aliases for the same "
                "mean-opacity penalty; at most one may be non-zero"
            )
        if self.config.random_init and self.config.camera_optimizer.pose_init == "random":
            raise ValueError(
                "Simultaneously removing point-cloud and camera-pose priors is not a "
                "defined paper protocol; use one component ablation at a time"
            )
        if self.config.strategy == "mcmc" and self.config.gs2ci_density_control != "oscar":
            raise ValueError("MCMC strategy cannot be combined with a DefaultStrategy density-control variant")

        super().populate_modules()

        if self.config.strategy == "default" and self.config.gs2ci_density_control == "oscar":
            self.strategy = GS2CIDefaultStrategy(
                prune_opa=self.config.cull_alpha_thresh,
                grow_grad2d=self.config.densify_grad_thresh,
                grow_scale3d=self.config.densify_size_thresh,
                grow_scale2d=self.config.split_screen_size,
                prune_scale3d=self.config.cull_scale_thresh,
                prune_scale2d=self.config.cull_screen_size,
                refine_scale2d_stop_iter=self.config.stop_screen_size_at,
                refine_start_iter=self.config.warmup_length,
                refine_stop_iter=self.config.stop_split_at,
                reset_every=self.config.reset_alpha_every * self.config.refine_every,
                refine_every=self.config.refine_every,
                pause_refine_after_reset=self.num_train_data + self.config.refine_every,
                absgrad=self.config.use_absgrad,
                revised_opacity=False,
                verbose=True,
                max_gaussians_step_threshold=self.config.max_gaussians_step_threshold,
                max_gaussians_limit=self.config.max_gaussians_limit,
                use_opacity_knn_split=self.config.oscar_use_opacity_knn,
                use_gaussian_cap=self.config.oscar_use_gaussian_cap,
                use_revised_opacity=self.config.oscar_use_revised_opacity,
                use_opacity_reset=self.config.oscar_use_opacity_reset,
            )
            self.strategy_state = self.strategy.initialize_state(scene_scale=1.0)
        elif self.config.strategy == "default":
            self.strategy = DefaultStrategy(
                prune_opa=self.config.cull_alpha_thresh,
                grow_grad2d=self.config.densify_grad_thresh,
                grow_scale3d=self.config.densify_size_thresh,
                grow_scale2d=self.config.split_screen_size,
                prune_scale3d=self.config.cull_scale_thresh,
                prune_scale2d=self.config.cull_screen_size,
                refine_scale2d_stop_iter=self.config.stop_screen_size_at,
                refine_start_iter=self.config.warmup_length,
                refine_stop_iter=self.config.stop_split_at,
                reset_every=self.config.reset_alpha_every * self.config.refine_every,
                refine_every=self.config.refine_every,
                pause_refine_after_reset=self.num_train_data + self.config.refine_every,
                absgrad=self.config.use_absgrad,
                revised_opacity=self.config.gs2ci_density_control == "revisiting_adc",
                verbose=True,
            )
            self.strategy_state = self.strategy.initialize_state(scene_scale=1.0)
        elif self.config.strategy == "mcmc":
            self.strategy = MCMCStrategy(
                cap_max=self.config.max_gs_num,
                noise_lr=self.config.noise_lr,
                refine_start_iter=self.config.warmup_length,
                refine_stop_iter=self.config.stop_split_at,
                refine_every=self.config.refine_every,
                min_opacity=self.config.cull_alpha_thresh,
                verbose=False,
            )
            self.strategy_state = self.strategy.initialize_state()
        else:
            raise ValueError(f"Unsupported density strategy: {self.config.strategy}")

        self.camera_optimizer = GS2CICameraOptimizer(
            config=self.config.camera_optimizer,
            cameras=None,
            device=next(self.parameters()).device,
        )

    def step_cb(self, optimizers, step: int) -> None:
        """Expose optimizer and scheduler state to the selected strategy."""
        self.step = step
        self.optimizers = optimizers.optimizers
        self.schedulers = optimizers.schedulers

    def step_post_backward(self, step: int) -> None:
        """Run the selected density-control callback."""
        assert step == self.step
        if isinstance(self.strategy, MCMCStrategy):
            self.strategy.step_post_backward(
                params=self.gauss_params,
                optimizers=self.optimizers,
                state=self.strategy_state,
                step=step,
                info=self.info,
                lr=self.schedulers["means"].get_last_lr()[0],
            )
            return
        if isinstance(self.strategy, DefaultStrategy):
            self.strategy.step_post_backward(
                params=self.gauss_params,
                optimizers=self.optimizers,
                state=self.strategy_state,
                step=step,
                info=self.info,
                packed=False,
            )
            return
        raise ValueError(f"Unknown strategy: {type(self.strategy).__name__}")

    def set_cameras(self, cameras) -> None:
        """Set cameras for the camera optimizer.

        Args:
            cameras: Cameras to be used for optimization
        """
        if self.camera_optimizer is not None:
            device = next(self.parameters()).device
            metadata = cameras.metadata
            cameras = cameras.to(device)
            cameras.metadata = metadata

            n = len(cameras)
            print(f"[INFO] ====== Camera Intrinsics Summary ({n} cameras) ======")
            for i in range(n):
                print(f"  Camera {i}: fx={cameras.fx[i].item():.2f}, fy={cameras.fy[i].item():.2f}, "
                      f"cx={cameras.cx[i].item():.2f}, cy={cameras.cy[i].item():.2f}, "
                      f"W={cameras.width[i].item()}, H={cameras.height[i].item()}")
            fx_all = cameras.fx.squeeze()
            fy_all = cameras.fy.squeeze()
            if n > 1:
                fx_same = torch.allclose(fx_all, fx_all[0].expand_as(fx_all), atol=1e-3)
                fy_same = torch.allclose(fy_all, fy_all[0].expand_as(fy_all), atol=1e-3)
                print(f"  Intrinsics unified: fx={'YES' if fx_same else 'NO'}, fy={'YES' if fy_same else 'NO'}")
            print("[INFO] =====================================================")

            if n > 0 and n != self.config.num_base_cameras:
                old_n = self.config.num_base_cameras
                self.config.num_base_cameras = n
                print(
                    f"[INFO] Updated num_base_cameras from {old_n} to {n}; "
                    f"densify_grad_thresh remains {self.config.densify_grad_thresh:.6g}"
                )

            if self.config.camera_optimizer.pose_init == "random":
                seed_points = getattr(self, "seed_points", None)
                if seed_points is None or len(seed_points) == 0 or seed_points[0] is None:
                    raise RuntimeError(
                        "The no-camera-pose profile requires a nonempty selected point cloud "
                        "to define its scene-visible random-camera extent"
                    )
                points = seed_points[0].to(device)
                finite = torch.isfinite(points).all(dim=-1)
                if not finite.any():
                    raise RuntimeError(
                        "The no-camera-pose profile requires finite selected point-cloud coordinates"
                    )
                points = points[finite]
                q05 = torch.quantile(points, 0.05, dim=0)
                q95 = torch.quantile(points, 0.95, dim=0)
                scene_center = 0.5 * (q05 + q95)
                scene_radius = torch.linalg.norm(q95 - q05).clamp_min(
                    torch.tensor(0.8, device=device, dtype=points.dtype)
                ) * 1.5
                self.camera_optimizer.set_scene_hint(scene_center, scene_radius)
                print(
                    "[INFO] Random-camera scene hint from selected point cloud: "
                    f"finite_points={int(finite.sum())}, radius={float(scene_radius):.6g}"
                )

            self.camera_optimizer.set_cameras(cameras)
            print(f"[INFO] Initialized camera optimizer with {n} cameras on device {device}")

    def forward(
            self,
            camera: Cameras,
            mode: TrajSamplingMode = "uniform",
    ) -> Dict[str, Union[torch.Tensor, List]]:
        return self.get_outputs(camera, mode)

    def calculate_measurement(self, views, mask):
        """
        Calculate compressed measurement.

        Args:
            views: Multi-view RGB data [num_views, 3, height, width]
            mask: Binary mask [num_views, height, width]

        Returns:
            measurement: Compressed measurement [3, height, width]
        """
        if mask.shape[0] != views.shape[0] or mask.shape[1] != views.shape[2] or mask.shape[2] != views.shape[3]:
            raise ValueError(f"Mask shape {mask.shape} does not match views shape {views.shape}")

        mask_expanded = mask.unsqueeze(1)  # [num_views, 1, height, width]
        measurement = (views * mask_expanded).sum(dim=0)  # [3, height, width]

        return measurement

    def get_outputs(self, camera: Cameras, mode: str = "mid") -> Dict[str, torch.Tensor]:
        """Get outputs for a camera.

        Args:
            camera: Camera to render from.
            mode: Mode to render in. One of ["start", "mid", "end", "uniform"]

        Returns:
            Dictionary of outputs.
        """
        if not isinstance(camera, Cameras):
            print("Called get_outputs with not a camera")
            return {}
        assert camera.shape[0] == 1, "Only one camera at a time"

        is_training = self.training

        # GS2CI: get virtual cameras
        if mode=="rendering":
            virtual_cameras = camera
        else:
            virtual_cameras = self.camera_optimizer.apply_to_camera(camera, mode)

        # cropping
        if self.crop_box is not None and not self.training:
            crop_ids = self.crop_box.within(self.means).squeeze()
            if crop_ids.sum() == 0:
                return self.get_empty_outputs(
                    int(camera.width.item()), int(camera.height.item()), self.background_color
                )
        else:
            crop_ids = None

        if crop_ids is not None:
            opacities_crop = self.opacities[crop_ids]
            means_crop = self.means[crop_ids]
            features_dc_crop = self.features_dc[crop_ids]
            features_rest_crop = self.features_rest[crop_ids]
            scales_crop = self.scales[crop_ids]
            quats_crop = self.quats[crop_ids]
        else:
            opacities_crop = self.opacities
            means_crop = self.means
            features_dc_crop = self.features_dc
            features_rest_crop = self.features_rest
            scales_crop = self.scales
            quats_crop = self.quats

        colors_crop = torch.cat((features_dc_crop[:, None, :], features_rest_crop), dim=1)

        # GS2CI: render virtual views
        virtual_views_rgb = []
        virtual_views_alpha = []

        for i, cam in enumerate(virtual_cameras):
            camera_scale_fac = self._get_downscale_factor()
            cam.rescale_output_resolution(1 / camera_scale_fac)
            viewmat = get_viewmat(cam.camera_to_worlds)
            K = cam.get_intrinsics_matrices().cuda()
            if len(K.shape) == 2:
                K = K.unsqueeze(0)
            W, H = int(cam.width.item()), int(cam.height.item())
            self.last_size = (H, W)
            cam.rescale_output_resolution(camera_scale_fac)  # type: ignore

            if self.config.sh_degree > 0:
                sh_degree_to_use = min(self.step // self.config.sh_degree_interval, self.config.sh_degree)
            else:
                colors_crop = torch.sigmoid(colors_crop).squeeze(1)  # [N, 1, 3] -> [N, 3]
                sh_degree_to_use = None

            render, alpha, self.info = rasterization(
                means=means_crop,
                quats=quats_crop,
                scales=torch.exp(scales_crop),
                opacities=torch.sigmoid(opacities_crop).squeeze(-1),
                colors=colors_crop,
                viewmats=viewmat,
                Ks=K,
                width=W,
                height=H,
                packed=False,
                near_plane=0.01,
                far_plane=1e10,
                render_mode="RGB",
                sh_degree=sh_degree_to_use,
                sparse_grad=False,
                absgrad=(
                    self.strategy.absgrad
                    if isinstance(self.strategy, (DefaultStrategy, GS2CIDefaultStrategy))
                    else False
                ),
                rasterize_mode=self.config.rasterize_mode,
            )
            if self.training and isinstance(self.strategy, DefaultStrategy):
                self.strategy.step_pre_backward(
                    self.gauss_params, self.optimizers, self.strategy_state, self.step, self.info
                )
            alpha = alpha[:, ...]

            background = self._get_background_color()
            rgb = render[:, ..., :3] + (1 - alpha) * background
            rgb = torch.clamp(rgb, 0.0, 1.0)

            if background.shape[0] == 3 and not self.training:
                background = background.expand(H, W, 3)

            virtual_views_rgb.append(rgb.squeeze(0))
            virtual_views_alpha.append(alpha.squeeze(0))

        # Stack virtual views
        stacked_rgb = torch.stack(virtual_views_rgb, dim=0)  # (num_img, H, W, 3)
        stacked_alpha = torch.stack(virtual_views_alpha, dim=0)  # (num_img, H, W, 1)

        if mode=="rendering":
            return {"rgb": stacked_rgb, "alpha": stacked_alpha}

        if mode == "uniform" and is_training:
            num_imgs, H, W, _ = stacked_rgb.shape

            if self.mask is None:
                raise RuntimeError("SCI masks were not loaded")

            if self.mask.device != stacked_rgb.device:
                self.mask = self.mask.to(stacked_rgb.device)

            if self.mask.shape[0] != num_imgs:
                raise ValueError(
                    f"SCI mask view count mismatch: mask has {self.mask.shape[0]} views, "
                    f"but rendered stack has {num_imgs}. Mask source: {self.mask_source}"
                )
            elif self.mask.shape[1:] != (H, W):
                raise ValueError(
                    f"SCI mask resolution mismatch: mask has {tuple(self.mask.shape[1:])}, "
                    f"but rendered stack is {(H, W)}. Mask source: {self.mask_source}"
                )

            rgb_for_mask = stacked_rgb.permute(0, 3, 1, 2)  # [num_img, 3, H, W]
            mask_expanded = self.mask.unsqueeze(1)  # [num_img, 1, H, W]
            rgb_measurement = (rgb_for_mask * mask_expanded).sum(dim=0)  # [3, H, W]
            rgb = rgb_measurement.permute(1, 2, 0)  # [H, W, 3]
            alpha = (stacked_alpha * self.mask.unsqueeze(-1)).sum(dim=0)  # [H, W, 1]

            is_snapshot = True
        else:
            rgb = stacked_rgb.mean(dim=0)  # [H, W, 3]
            alpha = stacked_alpha.mean(dim=0)  # [H, W, 1]
            is_snapshot = False

        output_dict = {
            "rgb": rgb,
            "accumulation": alpha,
            "background": background,
            "is_snapshot": is_snapshot,
        }

        if is_snapshot:
            output_dict["virtual_views_rgb"] = [view.detach().cpu() for view in virtual_views_rgb]
            output_dict["virtual_views_alpha"] = [view.detach().cpu() for view in virtual_views_alpha]
            output_dict["mask"] = self.mask

        return output_dict

    @torch.no_grad()
    def get_outputs_for_camera(
            self,
            camera: Cameras,
            obb_box: Optional[OrientedBox] = None,
            mode: TrajSamplingMode = "mid",
    ) -> Dict[str, torch.Tensor]:
        """Takes in a camera, generates the raybundle, and computes the output of the model.
        Overridden for a camera-based gaussian model.
        """
        assert camera is not None, "must provide camera to gaussian model"
        self.set_crop(obb_box)
        # GS2CI: camera.to(device) will drop metadata
        metadata = camera.metadata
        camera = camera.to(self.device)
        camera.metadata = metadata
        outs = self.get_outputs(camera, mode=mode)
        return outs  # type: ignore

    def get_loss_dict(self, outputs, batch, metrics_dict=None):
        """
        Compute loss dictionary.

        Args:
            outputs: Model outputs
            batch: Batch data
            metrics_dict: Metrics dictionary

        Returns:
            loss_dict: Loss dictionary
        """
        loss_dict = super().get_loss_dict(outputs, batch, metrics_dict)

        # Nerfstudio versions differ in whether Splatfacto adds the MCMC
        # regularizers. Add them only when the parent did not.
        if self.config.mcmc_opacity_reg > 0.0 and "mcmc_opacity_reg" not in loss_dict:
            loss_dict["mcmc_opacity_reg"] = (
                self.config.mcmc_opacity_reg
                * torch.sigmoid(self.gauss_params["opacities"]).abs().mean()
            )
        if self.config.mcmc_scale_reg > 0.0 and "mcmc_scale_reg" not in loss_dict:
            loss_dict["mcmc_scale_reg"] = (
                self.config.mcmc_scale_reg
                * torch.exp(self.gauss_params["scales"]).abs().mean()
            )

        if self.config.opacity_reg_weight > 0.0:
            loss_dict["opacity_reg"] = (
                self.config.opacity_reg_weight
                * torch.sigmoid(self.gauss_params["opacities"]).abs().mean()
            )

        self.camera_optimizer.get_loss_dict(loss_dict)

        return loss_dict

    def get_metrics_dict(self, outputs, batch) -> Dict[str, torch.Tensor]:
        metrics_dict = super().get_metrics_dict(outputs, batch)
        self.camera_optimizer.get_metrics_dict(metrics_dict)
        return metrics_dict

    def get_param_groups(self) -> Dict[str, List[torch.nn.Parameter]]:
        param_groups = super().get_param_groups()
        if "camera_opt" not in param_groups:
            self.camera_optimizer.get_param_groups(param_groups=param_groups)
        return param_groups

    def _get_downscale_factor(self):
        if self.training:
            if self.config.resolution_schedule == 0 or self.config.num_downscales == 0:
                return 1
            return 2 ** max(
                (self.config.num_downscales - self.step // self.config.resolution_schedule),
                0,
            )
        else:
            return 1

    def render_for_distillation(
        self, camera: Cameras, return_aux: bool = False
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """Render a single camera for DiFix3D distillation.

        Performs rasterization without calling strategy.step_pre_backward,
        avoiding side effects on densification stats.

        Args:
            camera: A single Cameras object (shape [1]).

        Returns:
            RGB image [1, H, W, 3], or RGB plus auxiliary maps when requested.
        """
        camera_scale_fac = self._get_downscale_factor()
        camera.rescale_output_resolution(1 / camera_scale_fac)
        viewmat = get_viewmat(camera.camera_to_worlds)
        K = camera.get_intrinsics_matrices().cuda()
        if len(K.shape) == 2:
            K = K.unsqueeze(0)
        W, H = int(camera.width.item()), int(camera.height.item())
        camera.rescale_output_resolution(camera_scale_fac)

        colors_crop = torch.cat((self.features_dc[:, None, :], self.features_rest), dim=1)
        if self.config.sh_degree > 0:
            sh_degree_to_use = min(
                self.step // self.config.sh_degree_interval, self.config.sh_degree
            )
        else:
            colors_crop = torch.sigmoid(colors_crop).squeeze(1)
            sh_degree_to_use = None

        render, alpha, _ = rasterization(
            means=self.means,
            quats=self.quats,
            scales=torch.exp(self.scales),
            opacities=torch.sigmoid(self.opacities).squeeze(-1),
            colors=colors_crop,
            viewmats=viewmat,
            Ks=K,
            width=W,
            height=H,
            packed=False,
            near_plane=0.01,
            far_plane=1e10,
            render_mode="RGB",
            sh_degree=sh_degree_to_use,
            sparse_grad=False,
            absgrad=False,
            rasterize_mode=self.config.rasterize_mode,
        )

        background = self._get_background_color()
        rgb = render[:, ..., :3] + (1 - alpha) * background
        rgb = torch.clamp(rgb, 0.0, 1.0)
        if return_aux:
            return {"rgb": rgb, "alpha": alpha}
        return rgb

    def _calculate_eps2d(self, height, width):
        """
        Calculate eps2d (low-pass filter value) based on current iteration, image size, and number of gaussians.
        Similar to the coarse-to-fine (c2f) approach in some Gaussian Splatting implementations.

        Args:
            height: Image height
            width: Image width

        Returns:
            eps2d: Low pass filter value
        """
        N = self.means.shape[0]

        low_pass = max(height * width / N / (9 * np.pi), 0.3)

        densify_until_iter = getattr(self.config, 'stop_split_at', 15000)
        c2f_every_step = self.config.c2f_every_step if self.config.c2f_every_step is not None else self.config.refine_every

        if self.step == 0 or (self.step % c2f_every_step == 0 and self.step < densify_until_iter):
            if self.config.c2f_max_lowpass > 0:
                if self.step == 0:
                    print(f'[INFO]low_pass: {self.config.c2f_max_lowpass}')
                low_pass = min(low_pass, self.config.c2f_max_lowpass)

            if self.training:
                print(f"[ITER {self.step}] Low pass filter (eps2d): {low_pass}")

        return low_pass
