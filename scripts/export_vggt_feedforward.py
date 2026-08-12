#!/usr/bin/env python3
"""Export crop-preprocessed VGGT feed-forward geometry as a COLMAP model."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pycolmap
import torch
from PIL import Image
from scipy.spatial.transform import Rotation


TARGET_SIZE = 518
MAX_POINTS_LIMIT = 15_000
CONFIDENCE_FRACTION = 1.0
SEED = 42


def strict_uniform_candidate_positions(candidate_count: int, max_points: int) -> np.ndarray:
    """Select an ordered, deterministic, uniformly spaced subset at or below the cap."""

    if candidate_count < 0:
        raise ValueError("candidate_count must be non-negative")
    if max_points <= 0:
        raise ValueError("max_points must be positive")
    retained = min(candidate_count, max_points)
    if retained == candidate_count:
        return np.arange(candidate_count, dtype=np.int64)
    return (
        np.arange(retained, dtype=np.int64) * np.int64(candidate_count) // np.int64(retained)
    )


def preprocess_metadata(image_path: Path, target_size: int = TARGET_SIZE) -> dict[str, float | int]:
    """Mirror official VGGT crop preprocessing for source-coordinate recovery."""

    with Image.open(image_path) as image:
        original_width, original_height = image.size
    resized_width = target_size
    resized_height = round(original_height * (resized_width / original_width) / 14) * 14
    if resized_height <= 0:
        raise ValueError(f"Image aspect ratio is unsupported by VGGT crop preprocessing: {image_path}")
    crop_top = max(0, (resized_height - target_size) // 2)
    return {
        "original_width": original_width,
        "original_height": original_height,
        "resized_width": resized_width,
        "resized_height": resized_height,
        "processed_width": resized_width,
        "processed_height": min(resized_height, target_size),
        "crop_top": crop_top,
        "batch_pad_left": 0,
        "batch_pad_top": 0,
        "x_scale": original_width / resized_width,
        "y_scale": original_height / resized_height,
    }


def add_batch_padding(metadata: list[dict[str, float | int]], width: int, height: int) -> None:
    """Record the centering performed when VGGT batches different crop heights."""

    for item in metadata:
        processed_width = int(item["processed_width"])
        processed_height = int(item["processed_height"])
        if processed_width > width or processed_height > height:
            raise ValueError("VGGT batch dimensions are smaller than a preprocessed image")
        item["batch_pad_left"] = (width - processed_width) // 2
        item["batch_pad_top"] = (height - processed_height) // 2


def to_original_coordinates(x: int, y: int, metadata: dict[str, float | int]) -> tuple[float, float]:
    """Map one VGGT crop pixel back into its original image coordinate system."""

    source_x = (x - int(metadata["batch_pad_left"])) * float(metadata["x_scale"])
    source_y = (
        y - int(metadata["batch_pad_top"]) + int(metadata["crop_top"])
    ) * float(metadata["y_scale"])
    return source_x, source_y


def intrinsic_for_original_image(
    intrinsic: np.ndarray, metadata: dict[str, float | int]
) -> tuple[float, float, float, float]:
    """Convert a crop-coordinate PINHOLE intrinsic matrix to original coordinates."""

    x_scale = float(metadata["x_scale"])
    y_scale = float(metadata["y_scale"])
    fx = float(intrinsic[0, 0]) * x_scale
    fy = float(intrinsic[1, 1]) * y_scale
    cx = (float(intrinsic[0, 2]) - int(metadata["batch_pad_left"])) * x_scale
    cy = (
        float(intrinsic[1, 2])
        - int(metadata["batch_pad_top"])
        + int(metadata["crop_top"])
    ) * y_scale
    return fx, fy, cx, cy


def prepare_points(
    world_points: np.ndarray,
    confidence: np.ndarray,
    colors: np.ndarray,
    metadata: list[dict[str, float | int]],
    confidence_fraction: float,
    scene_scale: float,
    max_points: int,
) -> tuple[list[dict[str, Any]], list[list[tuple[float, float, int]]]]:
    """Filter and uniformly sample dense VGGT points, preserving singleton tracks."""

    if confidence_fraction != CONFIDENCE_FRACTION:
        raise ValueError(f"Feed-forward fallback confidence must be {CONFIDENCE_FRACTION}")
    if not 0 < max_points <= MAX_POINTS_LIMIT:
        raise ValueError(f"max_points must be in [1, {MAX_POINTS_LIMIT}]")
    if world_points.ndim != 4 or world_points.shape[-1] != 3:
        raise ValueError(f"world_points must have shape (frames, height, width, 3); got {world_points.shape}")

    frame_count, height, width = world_points.shape[:3]
    if len(metadata) != frame_count:
        raise ValueError("metadata count does not match the VGGT frame count")
    if confidence.size != frame_count * height * width:
        raise ValueError("confidence shape does not match the VGGT point map")
    if colors.shape != world_points.shape:
        raise ValueError("color shape does not match the VGGT point map")

    vertices = world_points.reshape(-1, 3) * scene_scale
    flattened_confidence = confidence.reshape(-1)
    flattened_colors = colors.reshape(-1, 3)
    finite_confidence = np.isfinite(flattened_confidence) & (flattened_confidence > 1e-5)
    if not np.any(finite_confidence):
        raise ValueError("VGGT did not predict any finite positive-confidence point")

    # The protocol fixes the retained fraction to 1.0. Keeping the percentile
    # expression makes the policy explicit while retaining every valid prediction.
    threshold = np.percentile(flattened_confidence[finite_confidence], 0.0)
    eligible = (
        finite_confidence
        & (flattened_confidence >= threshold)
        & np.all(np.isfinite(vertices), axis=1)
    )
    y_coordinates, x_coordinates = np.indices((height, width))
    for frame_index, frame_metadata in enumerate(metadata):
        source_x = (
            x_coordinates - int(frame_metadata["batch_pad_left"])
        ) * float(frame_metadata["x_scale"])
        source_y = (
            y_coordinates
            - int(frame_metadata["batch_pad_top"])
            + int(frame_metadata["crop_top"])
        ) * float(frame_metadata["y_scale"])
        in_source_bounds = (
            (source_x >= 0)
            & (source_x < int(frame_metadata["original_width"]))
            & (source_y >= 0)
            & (source_y < int(frame_metadata["original_height"]))
        )
        start = frame_index * height * width
        eligible[start : start + height * width] &= in_source_bounds.reshape(-1)
    candidates = np.flatnonzero(eligible)
    if not len(candidates):
        raise ValueError("VGGT did not predict any finite in-frame point")
    positions = strict_uniform_candidate_positions(len(candidates), max_points)
    selected = candidates[positions]

    points: list[dict[str, Any]] = []
    point_indices: dict[tuple[int, int, int], list[int]] = {}
    observations: list[list[tuple[float, float, int]]] = [[] for _ in range(frame_count)]
    for flat_index_value in selected:
        flat_index = int(flat_index_value)
        frame_index, remainder = divmod(flat_index, height * width)
        y, x = divmod(remainder, width)
        source_x, source_y = to_original_coordinates(x, y, metadata[frame_index])
        frame_metadata = metadata[frame_index]
        if not (
            0 <= source_x < int(frame_metadata["original_width"])
            and 0 <= source_y < int(frame_metadata["original_height"])
        ):
            continue

        xyz = vertices[flat_index]
        if not np.all(np.isfinite(xyz)):
            continue
        point_key = tuple(int(value) for value in np.round(xyz * 300).astype(np.int64))
        collision_bucket = point_indices.setdefault(point_key, [])
        point_index = next(
            (
                candidate_index
                for candidate_index in collision_bucket
                if frame_index not in points[candidate_index]["observed_frames"]
            ),
            None,
        )
        if point_index is None:
            point_index = len(points)
            collision_bucket.append(point_index)
            points.append(
                {
                    "xyz": xyz,
                    "rgb": flattened_colors[flat_index],
                    "track": [],
                    "observed_frames": set(),
                }
            )

        point2d_index = len(observations[frame_index])
        points[point_index]["track"].append((frame_index, point2d_index))
        points[point_index]["observed_frames"].add(frame_index)
        observations[frame_index].append((source_x, source_y, point_index))

    if not points:
        raise ValueError("No sampled VGGT point projects into the source images")
    return points, observations


def write_colmap_text(
    output: Path,
    image_paths: list[Path],
    metadata: list[dict[str, float | int]],
    intrinsics: np.ndarray,
    extrinsics: np.ndarray,
    points: list[dict[str, Any]],
    observations: list[list[tuple[float, float, int]]],
    scene_scale: float,
) -> None:
    """Write the intermediate COLMAP text representation consumed by pycolmap."""

    if intrinsics.shape != (len(image_paths), 3, 3):
        raise ValueError(f"Unexpected intrinsic shape: {intrinsics.shape}")
    if extrinsics.shape != (len(image_paths), 3, 4):
        raise ValueError(f"Unexpected extrinsic shape: {extrinsics.shape}")
    if len(observations) != len(image_paths):
        raise ValueError("Observation-frame count does not match the image count")

    output.mkdir(parents=True, exist_ok=False)
    with (output / "cameras.txt").open("w", encoding="utf-8") as handle:
        handle.write("# Camera list with one line of data per camera:\n")
        handle.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        handle.write(f"# Number of cameras: {len(intrinsics)}\n")
        for index, intrinsic in enumerate(intrinsics):
            item = metadata[index]
            fx, fy, cx, cy = intrinsic_for_original_image(intrinsic, item)
            handle.write(
                f"{index + 1} PINHOLE {item['original_width']} {item['original_height']} "
                f"{fx:.17g} {fy:.17g} {cx:.17g} {cy:.17g}\n"
            )

    quaternions: list[np.ndarray] = []
    translations: list[np.ndarray] = []
    for extrinsic in extrinsics:
        xyzw = Rotation.from_matrix(extrinsic[:3, :3]).as_quat()
        quaternions.append(np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]]))
        translations.append(extrinsic[:3, 3] * scene_scale)

    with (output / "images.txt").open("w", encoding="utf-8") as handle:
        handle.write("# Image list with two lines of data per image:\n")
        handle.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        handle.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        mean_observations = sum(map(len, observations)) / max(len(observations), 1)
        handle.write(
            f"# Number of images: {len(image_paths)}, "
            f"mean observations per image: {mean_observations:.6g}\n"
        )
        for index, image_path in enumerate(image_paths):
            pose_values = (*quaternions[index], *translations[index])
            pose = " ".join(f"{float(value):.17g}" for value in pose_values)
            handle.write(f"{index + 1} {pose} {index + 1} {image_path.name}\n")
            handle.write(
                " ".join(
                    f"{x:.17g} {y:.17g} {point_index + 1}"
                    for x, y, point_index in observations[index]
                )
                + "\n"
            )

    with (output / "points3D.txt").open("w", encoding="utf-8") as handle:
        handle.write("# 3D point list with one line of data per point:\n")
        handle.write(
            "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, "
            "TRACK[] as (IMAGE_ID, POINT2D_IDX)\n"
        )
        mean_track = sum(len(point["track"]) for point in points) / max(len(points), 1)
        handle.write(f"# Number of points: {len(points)}, mean track length: {mean_track:.6g}\n")
        for index, point in enumerate(points):
            xyz = " ".join(f"{float(value):.17g}" for value in point["xyz"])
            rgb = " ".join(str(int(value)) for value in point["rgb"])
            track = " ".join(
                f"{frame_index + 1} {point2d_index}"
                for frame_index, point2d_index in point["track"]
            )
            handle.write(f"{index + 1} {xyz} {rgb} 1 {track}\n")


def camera_model_name(camera: Any) -> str:
    """Return a pycolmap camera model name across supported pycolmap versions."""

    if hasattr(camera, "model_name"):
        model_name = camera.model_name
        return str(model_name() if callable(model_name) else model_name)
    return str(camera.model).split(".")[-1]


def track_length(point: Any) -> int:
    """Return a pycolmap track length across supported pycolmap versions."""

    track = point.track
    if hasattr(track, "length"):
        length = track.length
        return int(length() if callable(length) else length)
    return len(track.elements)


def validate_reconstruction(
    reconstruction: pycolmap.Reconstruction,
    image_paths: list[Path],
    expected_points: int,
    expected_observations: int,
) -> None:
    """Validate the model after a pycolmap read, including singleton tracks."""

    if hasattr(reconstruction, "check"):
        check_result = reconstruction.check()
        # pycolmap 0.6 validates by raising and returns None; newer releases
        # return a boolean. Support both without weakening a reported failure.
        if check_result is not None and not bool(check_result):
            raise RuntimeError("pycolmap consistency validation failed")
    if len(reconstruction.images) != len(image_paths):
        raise RuntimeError("COLMAP image count changed during serialization")
    if len(reconstruction.cameras) != len(image_paths):
        raise RuntimeError("Feed-forward export must retain one camera per frame")
    if len(reconstruction.points3D) != expected_points:
        raise RuntimeError("COLMAP point count changed during serialization")

    expected_names = {path.name for path in image_paths}
    actual_names = {image.name for image in reconstruction.images.values()}
    if actual_names != expected_names:
        raise RuntimeError("COLMAP image names changed during serialization")
    camera_ids = [image.camera_id for image in reconstruction.images.values()]
    if len(set(camera_ids)) != len(image_paths):
        raise RuntimeError("Feed-forward export must use distinct per-frame cameras")
    if any(camera_model_name(camera).upper() != "PINHOLE" for camera in reconstruction.cameras.values()):
        raise RuntimeError("Feed-forward export requires the PINHOLE camera model")
    if any(
        not np.all(np.isfinite(np.asarray(camera.params)))
        for camera in reconstruction.cameras.values()
    ):
        raise RuntimeError("COLMAP serialization produced non-finite camera parameters")
    for image in reconstruction.images.values():
        if not bool(image.registered):
            raise RuntimeError("COLMAP serialization produced an unregistered image")
        if not (
            np.all(np.isfinite(image.cam_from_world.rotation.matrix()))
            and np.all(np.isfinite(image.cam_from_world.translation))
            and all(np.all(np.isfinite(point.xy)) for point in image.points2D)
        ):
            raise RuntimeError("COLMAP serialization produced non-finite image geometry")

    realized_observations = sum(track_length(point) for point in reconstruction.points3D.values())
    if realized_observations != expected_observations:
        raise RuntimeError("COLMAP observation count changed during serialization")
    if any(track_length(point) < 1 for point in reconstruction.points3D.values()):
        raise RuntimeError("COLMAP serialization produced a point without observations")
    for point in reconstruction.points3D.values():
        if not np.all(np.isfinite(point.xyz)):
            raise RuntimeError("COLMAP serialization produced a non-finite point")
        image_ids = [element.image_id for element in point.track.elements]
        if len(image_ids) != len(set(image_ids)):
            raise RuntimeError("COLMAP serialization produced duplicate same-image track elements")


def materialize_colmap_model(
    output: Path,
    image_paths: list[Path],
    metadata: list[dict[str, float | int]],
    intrinsics: np.ndarray,
    extrinsics: np.ndarray,
    points: list[dict[str, Any]],
    observations: list[list[tuple[float, float, int]]],
    scene_scale: float,
) -> None:
    """Create normalized TXT+BIN files via pycolmap and validate a binary-only reopen."""

    output = output.resolve()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to overwrite output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    expected_observations = sum(map(len, observations))

    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        temporary_root = Path(temporary)
        model_dir = temporary_root / "model"
        write_colmap_text(
            model_dir,
            image_paths,
            metadata,
            intrinsics,
            extrinsics,
            points,
            observations,
            scene_scale,
        )

        text_reconstruction = pycolmap.Reconstruction(str(model_dir))
        validate_reconstruction(
            text_reconstruction, image_paths, len(points), expected_observations
        )
        text_reconstruction.write_binary(str(model_dir))
        text_reconstruction.write_text(str(model_dir))
        for filename in (
            "cameras.txt",
            "images.txt",
            "points3D.txt",
            "cameras.bin",
            "images.bin",
            "points3D.bin",
        ):
            if not (model_dir / filename).is_file():
                raise RuntimeError(f"pycolmap did not create {filename}")

        binary_only = temporary_root / "binary-only"
        binary_only.mkdir()
        for filename in ("cameras.bin", "images.bin", "points3D.bin"):
            shutil.copy2(model_dir / filename, binary_only / filename)
        reopened = pycolmap.Reconstruction(str(binary_only))
        validate_reconstruction(reopened, image_paths, len(points), expected_observations)
        model_dir.rename(output)


def load_model(model_source: str, device: str) -> torch.nn.Module:
    """Load VGGT from a Hugging Face ID/directory or an official local model.pt."""

    from vggt.models.vggt import VGGT

    source_path = Path(model_source).expanduser()
    if source_path.is_file():
        model = VGGT()
        state = torch.load(source_path, map_location="cpu")
        if isinstance(state, dict):
            for key in ("state_dict", "model_state_dict", "model"):
                nested = state.get(key)
                if isinstance(nested, dict):
                    state = nested
                    break
        model.load_state_dict(state)
    else:
        resolved_source = str(source_path.resolve()) if source_path.is_dir() else model_source
        model = VGGT.from_pretrained(resolved_source)
    return model.to(device).eval()


def positive_max_points(value: str) -> int:
    parsed = int(value)
    if not 0 < parsed <= MAX_POINTS_LIMIT:
        raise argparse.ArgumentTypeError(f"must be in [1, {MAX_POINTS_LIMIT}]")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-dir", type=Path, required=True, help="Directory containing images/")
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="New directory that will receive the COLMAP TXT+BIN model",
    )
    parser.add_argument(
        "--model",
        default="facebook/VGGT-1B",
        help="Hugging Face model ID/directory or an official local model.pt",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        choices=(CONFIDENCE_FRACTION,),
        default=CONFIDENCE_FRACTION,
        help="Fixed retained confidence fraction for this fallback (1.0)",
    )
    parser.add_argument("--max-points", type=positive_max_points, default=MAX_POINTS_LIMIT)
    parser.add_argument("--seed", type=int, choices=(SEED,), default=SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.enabled = False

    image_dir = args.scene_dir.expanduser().resolve() / "images"
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    image_paths = sorted(image_dir.iterdir())
    if not image_paths:
        raise FileNotFoundError(f"No VGGT proxy images found in {image_dir}")
    expected_names = [f"{index:03d}.png" for index in range(len(image_paths))]
    actual_names = [path.name for path in image_paths]
    if any(not path.is_file() for path in image_paths) or actual_names != expected_names:
        raise ValueError(f"VGGT proxy images must follow temporal names {expected_names}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = (
        torch.bfloat16
        if device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
        else torch.float16
    )
    model = load_model(args.model, device)
    from vggt.utils.geometry import unproject_depth_map_to_point_map
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    metadata = [preprocess_metadata(path) for path in image_paths]
    images = load_and_preprocess_images([str(path) for path in image_paths], mode="crop").to(device)
    add_batch_padding(metadata, images.shape[-1], images.shape[-2])

    with torch.no_grad():
        with torch.cuda.amp.autocast(enabled=device == "cuda", dtype=dtype):
            batched_images = images.unsqueeze(0)
            aggregated_tokens, patch_start = model.aggregator(batched_images)
        pose_encoding = model.camera_head(aggregated_tokens)[-1]
        extrinsics, intrinsics = pose_encoding_to_extri_intri(
            pose_encoding, batched_images.shape[-2:]
        )
        depth, depth_confidence = model.depth_head(
            aggregated_tokens, batched_images, patch_start
        )

    extrinsics_array = extrinsics.squeeze(0).cpu().numpy()
    intrinsics_array = intrinsics.squeeze(0).cpu().numpy()
    depth_array = depth.squeeze(0).cpu().numpy()
    confidence_array = depth_confidence.squeeze(0).cpu().numpy()
    world_points = unproject_depth_map_to_point_map(
        depth_array, extrinsics_array, intrinsics_array
    )
    colors = (images.permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)

    x_scale = float(metadata[0]["x_scale"])
    y_scale = float(metadata[0]["y_scale"])
    scene_scale = float(np.sqrt(x_scale * y_scale))
    points, observations = prepare_points(
        world_points,
        confidence_array,
        colors,
        metadata,
        args.confidence,
        scene_scale,
        args.max_points,
    )
    materialize_colmap_model(
        args.output_dir.expanduser(),
        image_paths,
        metadata,
        intrinsics_array,
        extrinsics_array,
        points,
        observations,
        scene_scale,
    )

    report = {
        "output_dir": str(args.output_dir.expanduser().resolve()),
        "images": len(image_paths),
        "cameras": len(image_paths),
        "points3D": len(points),
        "observations": sum(map(len, observations)),
        "singleton_points": sum(len(point["track"]) == 1 for point in points),
        "confidence_fraction": args.confidence,
        "max_points": args.max_points,
        "preprocessing": "official_vggt_crop",
        "camera_model": "PINHOLE",
        "scene_scale": scene_scale,
        "seed": args.seed,
    }
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
