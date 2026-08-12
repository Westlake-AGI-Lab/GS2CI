#!/usr/bin/env python3
"""Prepare an SCI scene and the degraded frames consumed by VGGT."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.interpolate import griddata

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from gs2ci.sci_initialization import (  # noqa: E402
    DEFAULT_MULTIPLEXING_THRESHOLD,
    build_adaptive_mask_vggt_proxy,
    select_proxy_mode,
)


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _natural_key(path: Path) -> tuple[object, ...]:
    return tuple(int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name))


def image_files(directory: Path) -> list[Path]:
    return sorted(
        (path for path in directory.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS),
        key=_natural_key,
    )


def load_rgb(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        image = np.load(path).astype(np.float64)
        if image.ndim == 3 and image.shape[0] in (1, 3, 4) and image.shape[-1] not in (1, 3, 4):
            image = np.moveaxis(image, 0, -1)
        if image.ndim == 2:
            image = np.repeat(image[..., None], 3, axis=-1)
        if image.shape[-1] == 1:
            image = np.repeat(image, 3, axis=-1)
        if image.shape[-1] != 3:
            raise ValueError(f"Expected an RGB measurement, got {image.shape} from {path}")
        return image
    with Image.open(path) as source:
        return np.asarray(source.convert("RGB"), dtype=np.float64) / 255.0


def load_masks(path: Path) -> np.ndarray:
    if path.is_file():
        masks = np.load(path).astype(np.float64)
        if masks.ndim == 2:
            masks = masks[None]
        if masks.ndim == 3 and masks.shape[0] > 64 and masks.shape[-1] <= 64:
            masks = np.moveaxis(masks, -1, 0)
    else:
        loaded = []
        for mask_path in image_files(path):
            with Image.open(mask_path) as source:
                mask = np.asarray(source.convert("L"), dtype=np.float64)
            loaded.append(mask / 255.0 if mask.max() > 1.0 else mask)
        if not loaded:
            raise FileNotFoundError(f"No mask images found in {path}")
        masks = np.stack(loaded)
    if masks.ndim != 3:
        raise ValueError(f"Expected masks with shape (N,H,W), got {masks.shape}")
    return (masks > 0.5).astype(np.float64)


def save_rgb(image: np.ndarray, path: Path) -> None:
    clipped = np.clip(image, 0.0, 1.0)
    Image.fromarray((clipped * 255.0 + 0.5).astype(np.uint8)).save(path)


def interpolate_masked(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    height, width = mask.shape
    yy, xx = np.mgrid[:height, :width]
    valid = mask > 0.5
    if not valid.any():
        return np.zeros_like(image)
    points = np.column_stack((xx[valid], yy[valid]))
    values = image[valid]
    interpolated = griddata(points, values, (xx, yy), method="linear", fill_value=np.nan)
    missing = np.any(np.isnan(interpolated), axis=-1)
    if missing.any():
        nearest = griddata(points, values, (xx, yy), method="nearest")
        interpolated[missing] = nearest[missing]
    return interpolated


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--frames", type=Path, help="Directory of clean RGB frames for synthetic SCI data")
    source.add_argument("--measurement", type=Path, help="Captured SCI measurement (.npy or image)")
    parser.add_argument("--masks", type=Path, required=True, help="Mask stack .npy or directory of mask images")
    parser.add_argument("--output", type=Path, required=True, help="Output scene directory")
    parser.add_argument(
        "--vggt-proxy",
        choices=("auto", "energy-normalized", "adaptive-mask-decoding"),
        default="auto",
        help=(
            "VGGT input construction. Auto uses Energy-Normalized Initialization below the "
            "high-multiplexing threshold and Adaptive Mask-Decoding Initialization above it."
        ),
    )
    parser.add_argument(
        "--multiplexing-threshold",
        type=float,
        default=DEFAULT_MULTIPLEXING_THRESHOLD,
        help=(
            "Mean active-mask count at which --vggt-proxy auto switches to "
            "Adaptive Mask-Decoding Initialization (default: 4)."
        ),
    )
    parser.add_argument("--copy-frames-as-gt", action="store_true", help="Copy input frames to output/gt")
    parser.add_argument("--overwrite", action="store_true", help="Replace generated files in an existing output")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = args.output.resolve()
    generated = [
        output / "images" / "meas.npy",
        output / "masks" / "mask.npy",
        output / "vggt" / "images",
        output / "vggt" / "query_budget.json",
        output / "vggt" / "vggt.log",
        output / "sparse",
        output / "intermediate",
        output / "vggt_proxy.json",
        output / "vggt_selector.json",
        output / "scene_metadata.json",
    ]
    if any(path.exists() for path in generated) and not args.overwrite:
        raise FileExistsError(f"Generated data already exists under {output}; pass --overwrite to replace it")
    if args.overwrite:
        for path in generated:
            if path.is_dir():
                shutil.rmtree(path)
            elif path.exists():
                path.unlink()

    masks = load_masks(args.masks.resolve())
    frames: list[np.ndarray] = []
    frame_paths: list[Path] = []
    if args.frames is not None:
        frame_paths = image_files(args.frames.resolve())
        frames = [load_rgb(path) for path in frame_paths]
        if len(frames) != masks.shape[0]:
            raise ValueError(f"Frame count {len(frames)} does not match mask count {masks.shape[0]}")
        frame_stack = np.stack(frames)
        if frame_stack.shape[1:3] != masks.shape[1:]:
            raise ValueError(f"Frame size {frame_stack.shape[1:3]} does not match masks {masks.shape[1:]}")
        measurement = np.sum(frame_stack * masks[..., None], axis=0)
    else:
        measurement = load_rgb(args.measurement.resolve())
        if measurement.shape[:2] != masks.shape[1:]:
            raise ValueError(f"Measurement size {measurement.shape[:2]} does not match masks {masks.shape[1:]}")

    images_dir = output / "images"
    masks_dir = output / "masks"
    vggt_dir = output / "vggt" / "images"
    intermediate_dir = output / "intermediate"
    for directory in (images_dir, masks_dir, vggt_dir, intermediate_dir):
        directory.mkdir(parents=True, exist_ok=True)

    np.save(images_dir / "meas.npy", measurement.astype(np.float32))
    np.save(masks_dir / "mask.npy", masks.astype(np.float32))
    active_count = masks.sum(axis=0)
    selected_proxy, mean_multiplicity = select_proxy_mode(
        masks,
        requested=args.vggt_proxy,
        multiplexing_threshold=args.multiplexing_threshold,
    )
    if selected_proxy == "energy-normalized":
        normalized = measurement / np.where(active_count[..., None] > 0, active_count[..., None], 1.0)
        normalized[active_count == 0] = 0.0
        np.save(intermediate_dir / "measurement_energy_normalized.npy", normalized.astype(np.float32))
        save_rgb(normalized, intermediate_dir / "measurement_energy_normalized.png")
        for index, mask in enumerate(masks):
            sparse = normalized * mask[..., None]
            interpolated = interpolate_masked(sparse, mask)
            save_rgb(interpolated, vggt_dir / f"{index:03d}.png")
        proxy_details = {
            "method": "energy_normalized_initialization",
            "input_contract": ["measurement", "actual_masks"],
            "external_prior_used": False,
            "camera_or_focal_input_used": False,
            "ground_truth_used": False,
        }
    else:
        decoded, window_map, proxy_details = build_adaptive_mask_vggt_proxy(measurement, masks)
        np.save(intermediate_dir / "vggt_adaptive_mask_decoded_float32.npy", decoded, allow_pickle=False)
        np.save(intermediate_dir / "vggt_adaptive_mask_window_map.npy", window_map, allow_pickle=False)
        for index, image in enumerate(decoded):
            save_rgb(image, vggt_dir / f"{index:03d}.png")

    proxy_images = []
    for index in range(masks.shape[0]):
        image_path = vggt_dir / f"{index:03d}.png"
        if not image_path.is_file() or image_path.is_symlink():
            raise RuntimeError(f"VGGT input image was not published as a regular file: {image_path}")
        proxy_images.append(
            {
                "name": image_path.name,
                "bytes": image_path.stat().st_size,
                "sha256": sha256_file(image_path),
            }
        )

    proxy_record = {
        "schema_version": 2,
        "requested_mode": args.vggt_proxy,
        "selected_mode": selected_proxy,
        "selection_rule": (
            "mean_measurement_multiplicity_at_least_threshold"
            if args.vggt_proxy == "auto"
            else "explicit_override"
        ),
        "mean_measurement_multiplicity": mean_multiplicity,
        "multiplexing_threshold": float(args.multiplexing_threshold),
        "details": proxy_details,
        "inputs": {
            "measurement": {
                "path": "images/meas.npy",
                "bytes": (images_dir / "meas.npy").stat().st_size,
                "sha256": sha256_file(images_dir / "meas.npy"),
            },
            "masks": {
                "path": "masks/mask.npy",
                "bytes": (masks_dir / "mask.npy").stat().st_size,
                "sha256": sha256_file(masks_dir / "mask.npy"),
            },
        },
        "images": proxy_images,
    }
    (output / "vggt_proxy.json").write_text(
        json.dumps(proxy_record, indent=2) + "\n", encoding="utf-8"
    )

    if args.copy_frames_as_gt:
        if not frame_paths:
            raise ValueError("--copy-frames-as-gt requires --frames")
        gt_dir = output / "gt"
        if gt_dir.exists() and args.overwrite:
            shutil.rmtree(gt_dir)
        gt_dir.mkdir(parents=True, exist_ok=True)
        for index, frame in enumerate(frames):
            save_rgb(frame, gt_dir / f"{index:03d}.png")

    metadata = {
        "schema_version": 2,
        "num_frames": int(masks.shape[0]),
        "compression_ratio": int(masks.shape[0]),
        "height": int(masks.shape[1]),
        "width": int(masks.shape[2]),
        "active_count_min": float(active_count.min()),
        "active_count_max": float(active_count.max()),
        "active_count_mean": float(active_count.mean()),
        "effective_mask_ratio": float(active_count.mean() / masks.shape[0]),
        "measurement_source": "synthesized_from_frames" if frames else "captured",
        "vggt_proxy_requested": args.vggt_proxy,
        "vggt_proxy_selected": selected_proxy,
        "mean_measurement_multiplicity": mean_multiplicity,
        "multiplexing_threshold": float(args.multiplexing_threshold),
        "vggt_preprocessing": proxy_details["method"],
        "vggt_proxy_manifest": "vggt_proxy.json",
    }
    (output / "scene_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
