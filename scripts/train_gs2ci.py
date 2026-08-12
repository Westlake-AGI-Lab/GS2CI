#!/usr/bin/env python3
"""Run the reproducible GS2CI coarse or fine training stage."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path


METHODS = ("ours", "sci-3dgs", "sci-mcmc", "sci-revadc")
ABLATIONS = (
    "full",
    "no-point-cloud",
    "no-camera-pose",
    "no-oscar",
    "no-opacity-reg",
    "no-pose-refine",
)

REQUIRED_GSPLAT_BACKEND_SYMBOLS = (
    "CameraModelType",
    "projection_ewa_3dgs_fused_fwd",
    "rasterize_to_pixels_3dgs_fwd",
)


def validate_gsplat_backend(environment: dict[str, str]) -> None:
    """Load the packaged gsplat backend before an expensive training run."""

    probe = f"""
from pathlib import Path
import gsplat
from gsplat import csrc as _C

if _C is None:
    raise RuntimeError("gsplat CUDA backend is unavailable")
required = {REQUIRED_GSPLAT_BACKEND_SYMBOLS!r}
missing = [symbol for symbol in required if not hasattr(_C, symbol)]
if missing:
    raise RuntimeError(f"gsplat CUDA backend is incompatible; missing: {{missing}}")
module_path = Path(_C.__file__).resolve()
package_root = Path(gsplat.__file__).resolve().parent
expected_module_path = package_root / "csrc.so"
if module_path != expected_module_path:
    raise RuntimeError(
        f"expected packaged gsplat backend {{expected_module_path}}, loaded {{module_path}}"
    )
print(f"Validated gsplat CUDA backend: {{module_path}}")
"""
    subprocess.run([sys.executable, "-c", probe], env=environment, check=True)


@dataclass(frozen=True)
class TrainingProfile:
    """Resolved, auditable strategy switches for one training run."""

    strategy: str = "default"
    density_control: str = "oscar"
    opacity_reg_weight: float = 0.01
    mcmc_opacity_reg: float = 0.0
    random_init: bool = False
    num_random: int = 50000
    random_scale: float = 10.0
    camera_mode: str = "colmap"
    camera_pose_init: str = "colmap"
    oscar_opacity_knn: bool = True
    oscar_gaussian_cap: bool = True
    oscar_revised_opacity: bool = True
    oscar_opacity_reset: bool = True


def resolve_training_profile(method: str, ablation: str) -> TrainingProfile:
    """Resolve paper method/ablation labels without scene-specific behavior."""

    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    if ablation not in ABLATIONS:
        raise ValueError(f"Unknown ablation: {ablation}")
    if method != "ours" and ablation != "full":
        raise ValueError("Component ablations are defined only for Ours")

    profile = TrainingProfile()
    if method == "sci-3dgs":
        return replace(
            profile,
            density_control="original_3dgs",
            opacity_reg_weight=0.0,
            oscar_opacity_knn=False,
            oscar_gaussian_cap=False,
            oscar_revised_opacity=False,
        )
    if method == "sci-revadc":
        return replace(
            profile,
            density_control="revisiting_adc",
            opacity_reg_weight=0.0,
            oscar_opacity_knn=False,
            oscar_gaussian_cap=False,
            oscar_revised_opacity=False,
        )
    if method == "sci-mcmc":
        return replace(
            profile,
            strategy="mcmc",
            opacity_reg_weight=0.0,
            mcmc_opacity_reg=0.01,
            oscar_opacity_knn=False,
            oscar_gaussian_cap=False,
            oscar_revised_opacity=False,
        )

    if ablation == "no-point-cloud":
        return replace(profile, random_init=True, num_random=15000, random_scale=4.0)
    if ablation == "no-camera-pose":
        return replace(profile, camera_pose_init="random")
    if ablation == "no-oscar":
        return replace(
            profile,
            opacity_reg_weight=0.0,
            oscar_opacity_knn=False,
            oscar_gaussian_cap=False,
            oscar_revised_opacity=False,
        )
    if ablation == "no-opacity-reg":
        return replace(profile, opacity_reg_weight=0.0)
    if ablation == "no-pose-refine":
        return replace(profile, camera_mode="off")
    return profile


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--experiment-name", default="gs2ci")
    parser.add_argument("--stage", choices=("coarse", "fine"), default="coarse")
    parser.add_argument("--method", choices=METHODS, default="ours")
    parser.add_argument("--ablation", choices=ABLATIONS, default="full")
    parser.add_argument("--load-dir", type=Path, help="Coarse nerfstudio_models directory; required for fine")
    parser.add_argument("--load-step", type=int, default=19999, help="Coarse checkpoint step used by the fine stage")
    parser.add_argument("--num-base-cameras", type=int, help="Defaults to the SCI mask count")
    parser.add_argument("--iterations", type=int, help="Defaults to 20000 coarse or 3000 fine iterations")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vis", choices=("tensorboard", "viewer", "wandb"), default="tensorboard")
    parser.add_argument("--difix-model", default="nvidia/difix_ref")
    parser.add_argument(
        "--difix-interp-fractions",
        default="0.5",
        help="Comma-separated interpolation fractions in (0,1) used by the fine-stage DiFix views.",
    )
    parser.add_argument(
        "--difix-extrap-scales",
        default="1.0",
        help="Comma-separated positive extrapolation scales used by the fine-stage DiFix views.",
    )
    parser.add_argument(
        "--difix-extrap-within-full-step",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Place fixed extrapolation scales along the path to the original full-step endpoint.",
    )
    parser.add_argument(
        "--difix-random-interp-count",
        type=int,
        default=0,
        help="Uniform random interpolation views per adjacent camera pair; 0 uses fixed fractions.",
    )
    parser.add_argument(
        "--difix-random-extrap-count",
        type=int,
        default=0,
        help="Uniform samples from each end camera to its full-step extrapolation; 0 uses fixed scales.",
    )
    parser.add_argument("--difix-random-view-seed", type=int, default=42)
    parser.add_argument(
        "--difix-interp-sampling-weights",
        default="",
        help="Optional comma-separated training-sampling weights matching fixed interpolation fractions.",
    )
    parser.add_argument(
        "--difix-extrap-sampling-weights",
        default="",
        help="Optional comma-separated training-sampling weights matching fixed extrapolation scales.",
    )
    parser.add_argument(
        "--difix-view-selection-seed",
        type=int,
        default=-1,
        help="Dedicated pseudo-view selection seed; negative preserves the original global RNG.",
    )
    parser.add_argument(
        "--visibility-mask",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply the fine-stage visibility soft mask; --no-visibility-mask is the paper ablation.",
    )
    parser.add_argument("--render-trajectories", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def mask_count(data: Path) -> int:
    import numpy as np

    path = data / "masks" / "mask.npy"
    if not path.is_file():
        raise FileNotFoundError(
            f"SCI mask not found at the canonical public path: {path}. "
            "Run scripts/prepare_sci_data.py first."
        )
    masks = np.load(path)
    if masks.ndim != 3:
        raise ValueError(f"Expected masks/mask.npy with shape (N,H,W), got {masks.shape}")
    return int(masks.shape[0])


def main() -> None:
    args = parse_args()
    if args.stage == "fine" and (args.method != "ours" or args.ablation != "full"):
        raise ValueError("The 2DVFM fine stage is defined only for full Ours")
    if args.stage == "coarse" and not args.visibility_mask:
        raise ValueError("--no-visibility-mask is meaningful only for the fine stage")
    profile = resolve_training_profile(args.method, args.ablation)
    data = args.data.resolve()
    if not (data / "sparse").exists():
        raise FileNotFoundError(f"Missing selected COLMAP model: {data / 'sparse'}")
    num_base = args.num_base_cameras or mask_count(data)
    iterations = args.iterations or (20000 if args.stage == "coarse" else 3000)
    ns_train = shutil.which("ns-train")
    if ns_train is None:
        if not args.dry_run:
            raise FileNotFoundError("ns-train is not on PATH; install this project with `pip install -e .`")
        ns_train = "ns-train"

    command = [
        ns_train,
        "gs2ci",
        "--output-dir",
        str(args.output_dir.resolve()),
        "--machine.seed",
        str(args.seed),
        "--experiment-name",
        args.experiment_name,
        "--data",
        str(data),
        "--max-num-iterations",
        str(iterations),
        "--pipeline.model.num-downscales",
        "0",
        "--pipeline.model.resolution-schedule",
        "3000",
        "--pipeline.model.densify-grad-thresh",
        "4e-4",
        "--pipeline.model.cull-alpha-thresh",
        "5e-3",
        "--pipeline.model.strategy",
        profile.strategy,
        "--pipeline.model.gs2ci-density-control",
        profile.density_control,
        "--pipeline.model.oscar-use-opacity-knn",
        str(profile.oscar_opacity_knn),
        "--pipeline.model.oscar-use-gaussian-cap",
        str(profile.oscar_gaussian_cap),
        "--pipeline.model.oscar-use-revised-opacity",
        str(profile.oscar_revised_opacity),
        "--pipeline.model.oscar-use-opacity-reset",
        str(profile.oscar_opacity_reset),
        "--pipeline.model.random-init",
        str(profile.random_init),
        "--pipeline.model.num-random",
        str(profile.num_random),
        "--pipeline.model.random-scale",
        str(profile.random_scale),
        "--pipeline.model.camera-optimizer.mode",
        profile.camera_mode,
        "--pipeline.model.camera-optimizer.pose-init",
        profile.camera_pose_init,
        "--pipeline.model.warmup-length",
        "500",
        "--pipeline.model.refine-every",
        "100",
        "--pipeline.model.reset-alpha-every",
        "30",
        "--pipeline.model.stop-split-at",
        "15000",
        "--pipeline.model.num-base-cameras",
        str(num_base),
        "--pipeline.model.max-gaussians-step-threshold",
        "7000",
        "--pipeline.model.max-gaussians-limit",
        "100000000",
        "--pipeline.model.mask-path",
        str(data / "masks" / "mask.npy"),
        "--pipeline.model.ssim-lambda",
        "0.1",
        "--pipeline.model.opacity-reg-weight",
        str(profile.opacity_reg_weight),
        "--pipeline.model.mcmc-opacity-reg",
        str(profile.mcmc_opacity_reg),
        "--optimizers.means.scheduler.max-steps",
        "30000",
        "--optimizers.means.optimizer.lr",
        "0.00016",
        "--optimizers.means.scheduler.lr-final",
        "1.6e-6",
        "--optimizers.camera-opt.optimizer.lr",
        "0.01",
        "--optimizers.camera-opt.scheduler.lr-final",
        "2e-5",
        "--optimizers.camera-opt.scheduler.max-steps",
        "30000",
        "--render-train-trajectories",
        str(args.render_trajectories),
        "--vis",
        args.vis,
    ]

    if args.stage == "coarse":
        command += ["--pipeline.model.enable-difix3d", "False"]
    else:
        if args.load_dir is None:
            raise ValueError("--load-dir is required for the fine stage")
        command += [
            "--load-dir",
            str(args.load_dir.resolve()),
            "--load-step",
            str(args.load_step),
            "--steps-per-save",
            str(iterations),
            "--steps-per-eval-all-images",
            "100000000",
            "--pipeline.model.enable-difix3d",
            "True",
            "--pipeline.model.difix3d-start-step",
            "20000",
            "--pipeline.model.difix3d-interval",
            "100000000",
            "--pipeline.model.difix3d-model-name",
            args.difix_model,
            "--pipeline.model.difix3d-timesteps",
            "400",
            "--pipeline.model.difix3d-interp-fractions",
            args.difix_interp_fractions,
            "--pipeline.model.difix3d-extrap-scales",
            args.difix_extrap_scales,
            "--pipeline.model.difix3d-extrap-within-full-step",
            str(args.difix_extrap_within_full_step),
            "--pipeline.model.difix3d-random-interp-count",
            str(args.difix_random_interp_count),
            "--pipeline.model.difix3d-random-extrap-count",
            str(args.difix_random_extrap_count),
            "--pipeline.model.difix3d-random-view-seed",
            str(args.difix_random_view_seed),
            "--pipeline.model.difix3d-interp-sampling-weights",
            args.difix_interp_sampling_weights,
            "--pipeline.model.difix3d-extrap-sampling-weights",
            args.difix_extrap_sampling_weights,
            "--pipeline.model.difix3d-view-selection-seed",
            str(args.difix_view_selection_seed),
            "--pipeline.model.difix3d-loss-weight",
            "0.006",
            "--pipeline.model.difix3d-extrap-loss-weight",
            "0.006",
            "--pipeline.model.difix3d-l1-weight",
            "0.8",
            "--pipeline.model.difix3d-extrap-l1-weight",
            "0.8",
            "--pipeline.model.difix3d-dists-weight",
            "0.01",
            "--pipeline.model.difix3d-extrap-dists-weight",
            "0.01",
            "--pipeline.model.difix3d-visibility-confidence",
            str(args.visibility_mask),
            "--pipeline.model.difix3d-visibility-threshold",
            "0.25",
            "--pipeline.model.difix3d-visibility-softness",
            "0.08",
            "--pipeline.model.difix3d-visibility-min-weight",
            "0.10",
        ]

    command += [
        "deblur-nerf-data",
        "--images-path",
        "vggt/images",
        "--colmap-path",
        "sparse",
        "--use-unified-focal-length",
        "True",
        "--preserve-input-scale",
        "True",
    ]
    print(" ".join(command))
    if args.dry_run:
        return
    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": args.gpu,
            "NERFSTUDIO_SEED": str(args.seed),
            "PYTHONHASHSEED": "0",
            "PYTHONDONTWRITEBYTECODE": "1",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        }
    )
    validate_gsplat_backend(env)
    subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
