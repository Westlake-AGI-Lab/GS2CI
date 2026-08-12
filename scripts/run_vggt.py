#!/usr/bin/env python3
"""Run audited VGGT tracking with geometry-aware fallbacks and export one model."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pycolmap

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from gs2ci.sci_initialization import select_proxy_mode  # noqa: E402


EXPECTED_VGGT_COMMIT = "44b3afbd1869d8bde4894dd8ea1e293112dd5eba"
EXPECTED_VGGT_NUMPY_VERSION = "1.26.4"
EXPECTED_VGGT_CV2_VERSION = "4.8.0"
EXPECTED_VGGT_OPENCV_DISTRIBUTION_VERSION = "4.8.0.76"
EXPECTED_VGGT_PLYFILE_VERSION = "1.1.3"
EXPECTED_VGGT_TORCH_VERSION = "2.1.2+cu118"
EXPECTED_VGGT_TORCHVISION_VERSION = "0.16.2+cu118"
EXPECTED_VGGT_CUDA_VERSION = "11.8"
EXPECTED_VGGT_CUDNN_VERSION = "8700"
SEED = 42
MAX_QUERY_POINTS = 2560
TRACKER_MAX_POINTS = 32768
FALLBACK_MAX_QUERY_POINTS = 4096
FALLBACK_MAX_POINTS = 15000
FALLBACK_ANCHOR_HYPOTHESES = 4
MIN_MEDIAN_COVERAGE = 0.10
MIN_ACTIVE_VIEW_FRACTION = 0.75
MIN_TRACK_YIELD = 0.25
MIN_NORMALIZED_COVISIBILITY = 0.10
MAX_STABLE_BA_FOCAL_DRIFT_FACTOR = 1.50
MAX_STABLE_REPROJECTION_WITH_LARGE_FOCAL_DRIFT = 0.40
MAX_PREBA_DENSE_CENTER_LOG_SHAPE_P90 = 0.10
MAX_PREBA_DENSE_CENTER_LOG_SHAPE_MAX = 0.15
MAX_PREBA_DENSE_RELATIVE_ROTATION_P90_DEGREES = 1.5
MAX_PREBA_DENSE_RELATIVE_ROTATION_MAX_DEGREES = 2.5
MAX_PREBA_DENSE_LOG_FOCAL_P90 = math.log(1.10)
MAX_PREBA_DENSE_LOG_FOCAL_MAX = math.log(1.15)
MIN_PREBA_DENSE_COVERAGE_GAIN = 0.20
PREPARED_IMAGE_SUFFIX = ".png"
PROXY_MODES = ("auto", "energy-normalized", "adaptive-mask-decoding")
PROXY_METHODS = {
    "energy-normalized": "energy_normalized_initialization",
    "adaptive-mask-decoding": "adaptive_mask_decoding_initialization",
}


def sparse_complete(path: Path) -> bool:
    return all((path / name).exists() for name in ("cameras.bin", "images.bin", "points3D.bin"))


def preparation_record(
    data: Path,
    expected_images: int,
    expected_mode: str,
) -> dict[str, object]:
    """Recompute and verify the VGGT-input mode before estimation starts."""

    metadata_path = data / "scene_metadata.json"
    proxy_path = data / "vggt_proxy.json"
    if not metadata_path.is_file() or not proxy_path.is_file():
        raise FileNotFoundError(
            "Prepared data must contain scene_metadata.json and vggt_proxy.json; "
            "run scripts/prepare_sci_data.py before VGGT"
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    proxy = json.loads(proxy_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict) or metadata.get("schema_version") != 2:
        raise ValueError("scene_metadata.json must use schema version 2")
    if not isinstance(proxy, dict) or proxy.get("schema_version") != 2:
        raise ValueError("vggt_proxy.json must use schema version 2; rerun prepare_sci_data.py")
    if int(metadata.get("num_frames", -1)) != expected_images:
        raise ValueError(
            f"VGGT input count {expected_images} does not match scene metadata {metadata.get('num_frames')}"
        )

    input_records = proxy.get("inputs")
    if not isinstance(input_records, dict):
        raise ValueError("VGGT proxy record must bind the SCI measurement and mask stack")
    verified_inputs: dict[str, dict[str, object]] = {}
    for label, relative in (
        ("measurement", Path("images/meas.npy")),
        ("masks", Path("masks/mask.npy")),
    ):
        record = input_records.get(label)
        if not isinstance(record, dict) or record.get("path") != relative.as_posix():
            raise ValueError(f"Invalid prepared {label} record")
        path = data / relative
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError(f"Prepared {label} not found as a regular file: {path}")
        size = path.stat().st_size
        digest = sha256_file(path)
        if record.get("bytes") != size or record.get("sha256") != digest:
            raise ValueError(f"Prepared {label} changed after VGGT input construction")
        verified_inputs[label] = {
            "path": relative.as_posix(),
            "bytes": size,
            "sha256": digest,
        }

    masks_path = data / "masks" / "mask.npy"
    masks = np.load(masks_path, allow_pickle=False)
    if masks.ndim != 3 or masks.shape[0] != expected_images:
        raise ValueError(
            f"Prepared mask stack must have shape ({expected_images}, H, W), got {masks.shape}"
        )

    requested_mode = proxy.get("requested_mode")
    selected_mode = proxy.get("selected_mode")
    if expected_mode not in PROXY_MODES:
        raise ValueError(f"Invalid expected VGGT proxy mode: {expected_mode!r}")
    if requested_mode not in PROXY_MODES:
        raise ValueError(f"Invalid requested VGGT proxy mode: {requested_mode!r}")
    if selected_mode not in PROXY_METHODS:
        raise ValueError(f"Invalid selected VGGT proxy mode: {selected_mode!r}")
    threshold = proxy.get("multiplexing_threshold")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError("VGGT proxy multiplexing threshold must be numeric")
    threshold = float(threshold)
    recomputed_mode, recomputed_multiplicity = select_proxy_mode(
        masks,
        requested=requested_mode,
        multiplexing_threshold=threshold,
    )
    if recomputed_mode != selected_mode:
        raise ValueError(
            "VGGT proxy mode does not match the actual masks: "
            f"recorded={selected_mode}, recomputed={recomputed_mode}"
        )
    if expected_mode == "auto":
        if requested_mode != "auto":
            raise ValueError(
                "--expected-proxy-mode auto requires preparation with --vggt-proxy auto"
            )
    elif selected_mode != expected_mode:
        raise ValueError(
            f"Expected VGGT proxy mode {expected_mode}, but prepared inputs use {selected_mode}"
        )

    def require_close(label: str, value: object, expected: float) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{label} must be numeric")
        if not math.isclose(float(value), expected, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"{label} differs from the actual masks: {value} != {expected}")

    require_close(
        "vggt_proxy mean_measurement_multiplicity",
        proxy.get("mean_measurement_multiplicity"),
        recomputed_multiplicity,
    )
    require_close(
        "scene_metadata mean_measurement_multiplicity",
        metadata.get("mean_measurement_multiplicity"),
        recomputed_multiplicity,
    )
    require_close(
        "scene_metadata multiplexing_threshold",
        metadata.get("multiplexing_threshold"),
        threshold,
    )
    require_close(
        "scene_metadata effective_mask_ratio",
        metadata.get("effective_mask_ratio"),
        recomputed_multiplicity / expected_images,
    )
    if int(metadata.get("compression_ratio", -1)) != expected_images:
        raise ValueError("Scene compression ratio does not match the prepared frame count")
    if (
        int(metadata.get("height", -1)) != masks.shape[1]
        or int(metadata.get("width", -1)) != masks.shape[2]
    ):
        raise ValueError("Scene dimensions do not match the prepared mask stack")
    if metadata.get("vggt_proxy_requested") != requested_mode:
        raise ValueError("Requested VGGT proxy mode differs between preparation records")
    if metadata.get("vggt_proxy_selected") != selected_mode:
        raise ValueError("Selected VGGT proxy mode differs between preparation records")
    expected_rule = (
        "mean_measurement_multiplicity_at_least_threshold"
        if requested_mode == "auto"
        else "explicit_override"
    )
    if proxy.get("selection_rule") != expected_rule:
        raise ValueError("VGGT proxy selection rule does not match the requested mode")

    details = proxy.get("details", {})
    if not isinstance(details, dict) or details.get("method") != PROXY_METHODS[selected_mode]:
        raise ValueError("VGGT proxy method does not match the selected mode")
    if metadata.get("vggt_preprocessing") != PROXY_METHODS[selected_mode]:
        raise ValueError("Scene preprocessing method does not match the selected VGGT proxy mode")
    if details.get("external_prior_used") is not False:
        raise ValueError("VGGT proxy record does not certify measurement-only initialization")
    if details.get("camera_or_focal_input_used") is not False:
        raise ValueError("VGGT proxy record indicates a forbidden camera or focal input")
    if details.get("ground_truth_used") is not False:
        raise ValueError("VGGT proxy record does not certify ground-truth-free initialization")
    if details.get("input_contract") != ["measurement", "actual_masks"]:
        raise ValueError("VGGT proxy record must certify measurement and actual masks as its only inputs")

    image_records = proxy.get("images")
    if not isinstance(image_records, list) or len(image_records) != expected_images:
        raise ValueError("VGGT proxy record must hash every prepared input image")
    verified_images: list[dict[str, object]] = []
    for index, record in enumerate(image_records):
        expected_name = f"{index:03d}.png"
        if not isinstance(record, dict) or record.get("name") != expected_name:
            raise ValueError(f"Invalid VGGT proxy image record at index {index}")
        image_path = data / "vggt" / "images" / expected_name
        if not image_path.is_file() or image_path.is_symlink():
            raise ValueError(f"VGGT proxy image is missing or not a regular file: {image_path}")
        size = image_path.stat().st_size
        digest = sha256_file(image_path)
        if record.get("bytes") != size or record.get("sha256") != digest:
            raise ValueError(f"VGGT proxy image changed after preparation: {expected_name}")
        verified_images.append({"name": expected_name, "bytes": size, "sha256": digest})

    return {
        "requested_mode": requested_mode,
        "selected_mode": selected_mode,
        "expected_mode": expected_mode,
        "mean_measurement_multiplicity": recomputed_multiplicity,
        "multiplexing_threshold": threshold,
        "method": details.get("method"),
        "inputs": verified_inputs,
        "images": verified_images,
        "exclusive_data_inputs": ["measurement", "actual_masks"],
        "external_prior_used": False,
        "focal_length_prior_used": False,
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_provenance(value: str | Path | None, default_source: str) -> dict[str, Any]:
    """Record a model identifier or hash a local file/tree without changing it."""

    if value is None:
        return {"kind": "upstream_default", "source": default_source}
    source = str(value)
    path = Path(source).expanduser()
    if not path.exists():
        if isinstance(value, Path):
            raise FileNotFoundError(f"Local model source not found: {path}")
        return {"kind": "upstream_identifier", "source": source}
    resolved = path.resolve()
    if resolved.is_file():
        return {
            "kind": "local_file",
            "source": str(resolved),
            "bytes": resolved.stat().st_size,
            "sha256": sha256_file(resolved),
        }
    if not resolved.is_dir():
        raise ValueError(f"Unsupported model source: {resolved}")
    files = sorted(
        candidate
        for candidate in resolved.rglob("*")
        if candidate.is_file() and ".git" not in candidate.relative_to(resolved).parts
    )
    if not files:
        raise ValueError(f"Local model directory contains no files: {resolved}")
    digest = hashlib.sha256()
    total_bytes = 0
    for candidate in files:
        relative = candidate.relative_to(resolved).as_posix()
        size = candidate.stat().st_size
        total_bytes += size
        digest.update(relative.encode("utf-8") + b"\0" + str(size).encode("ascii") + b"\0")
        with candidate.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    return {
        "kind": "local_directory",
        "source": str(resolved),
        "files": len(files),
        "bytes": total_bytes,
        "tree_sha256": digest.hexdigest(),
    }


def capture_implementation_provenance(
    launcher: Path,
    fallback_launcher: Path,
    dense_exporter: Path,
) -> dict[str, dict[str, object]]:
    """Hash every repository script that can affect an initialization run."""

    repository = Path(__file__).resolve().parents[1]
    scripts = {
        "orchestrator": Path(__file__).resolve(),
        "primary_launcher": launcher.resolve(),
        "tracked_fallback_launcher": fallback_launcher.resolve(),
        "dense_exporter": dense_exporter.resolve(),
        "shared_query_budget": launcher.resolve().with_name("vggt_query_budget.py"),
    }
    provenance: dict[str, dict[str, object]] = {}
    for name, path in scripts.items():
        if not path.is_file():
            raise FileNotFoundError(f"Initialization implementation file not found: {path}")
        try:
            relative = path.relative_to(repository).as_posix()
        except ValueError as error:
            raise ValueError(f"Initialization implementation is outside the repository: {path}") from error
        provenance[name] = {
            "path": relative,
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
    return provenance


def _connected_components(adjacency: np.ndarray) -> int:
    """Count components in a positive-weight adjacency matrix."""

    if adjacency.shape[0] == 0:
        return 0
    unseen = set(range(adjacency.shape[0]))
    components = 0
    while unseen:
        components += 1
        stack = [unseen.pop()]
        while stack:
            current = stack.pop()
            neighbors = set(np.flatnonzero(adjacency[current] > 0).tolist()) & unseen
            unseen.difference_update(neighbors)
            stack.extend(neighbors)
    return components


def audit_sparse(path: Path, grid_size: int) -> dict[str, Any]:
    """Audit image coverage, numerical validity, and multi-view connectivity."""

    reconstruction = pycolmap.Reconstruction(str(path))
    if hasattr(reconstruction, "check"):
        check_result = reconstruction.check()
        if check_result is not None and not bool(check_result):
            raise RuntimeError("pycolmap consistency validation failed")
    coverage = []
    observation_counts: dict[int, int] = {}
    image_ids = sorted(reconstruction.images)
    image_positions = {image_id: index for index, image_id in enumerate(image_ids)}
    covisibility = np.zeros((len(image_ids), len(image_ids)), dtype=np.float64)
    finite = True
    computed_reprojection_errors: list[float] = []
    focal_lengths_x: list[float] = []
    focal_lengths_y: list[float] = []
    normalized_focal_lengths_x: list[float] = []
    normalized_focal_lengths_y: list[float] = []
    horizontal_fields_of_view: list[float] = []
    vertical_fields_of_view: list[float] = []
    for camera in reconstruction.cameras.values():
        focal_x = float(camera.focal_length_x)
        focal_y = float(camera.focal_length_y)
        width = float(camera.width)
        height = float(camera.height)
        finite = finite and bool(
            np.isfinite(focal_x)
            and np.isfinite(focal_y)
            and focal_x > 0.0
            and focal_y > 0.0
            and width > 0.0
            and height > 0.0
        )
        if focal_x > 0.0 and focal_y > 0.0 and width > 0.0 and height > 0.0:
            focal_lengths_x.append(focal_x)
            focal_lengths_y.append(focal_y)
            normalized_focal_lengths_x.append(focal_x / width)
            normalized_focal_lengths_y.append(focal_y / height)
            horizontal_fields_of_view.append(
                float(np.degrees(2.0 * np.arctan(width / (2.0 * focal_x))))
            )
            vertical_fields_of_view.append(
                float(np.degrees(2.0 * np.arctan(height / (2.0 * focal_y))))
            )
    for image in reconstruction.images.values():
        camera = reconstruction.cameras[image.camera_id]
        finite = finite and bool(
            np.all(np.isfinite(np.asarray(camera.params)))
            and camera.width > 0
            and camera.height > 0
        )
        finite = finite and bool(
            np.all(np.isfinite(image.cam_from_world.rotation.matrix()))
            and np.all(np.isfinite(image.cam_from_world.translation))
        )
        occupied: set[tuple[int, int]] = set()
        observations = 0
        for point in image.points2D:
            has_point = (
                point.has_point3D()
                if hasattr(point, "has_point3D")
                else point.point3D_id in reconstruction.points3D
            )
            if not has_point:
                continue
            if point.point3D_id not in reconstruction.points3D:
                continue
            observations += 1
            x, y = point.xy
            finite_point = bool(np.all(np.isfinite(np.asarray(point.xy))))
            finite = finite and finite_point
            point3d = reconstruction.points3D[point.point3D_id]
            camera_point = (
                image.cam_from_world.rotation.matrix() @ point3d.xyz
                + image.cam_from_world.translation
            )
            if np.all(np.isfinite(camera_point)) and camera_point[2] > 1e-8:
                projected = np.asarray(camera.img_from_cam(camera_point)).reshape(-1, 2)[0]
                if finite_point and np.all(np.isfinite(projected)):
                    computed_reprojection_errors.append(
                        float(np.linalg.norm(projected - np.asarray(point.xy)))
                    )
            if finite_point and 0 <= x < camera.width and 0 <= y < camera.height:
                occupied.add(
                    (
                        min(grid_size - 1, int(x * grid_size / camera.width)),
                        min(grid_size - 1, int(y * grid_size / camera.height)),
                    )
                )
        observation_counts[image.image_id] = observations
        coverage.append(len(occupied) / float(grid_size * grid_size))

    track_lengths = []
    errors = []
    for point in reconstruction.points3D.values():
        finite = finite and bool(np.all(np.isfinite(point.xyz)))
        errors.append(point.error)
        views = sorted(
            {
                image_positions[element.image_id]
                for element in point.track.elements
                if element.image_id in image_positions
            }
        )
        track_lengths.append(len(views))
        for left_index, left in enumerate(views):
            for right in views[left_index + 1 :]:
                covisibility[left, right] += 1.0
                covisibility[right, left] += 1.0

    degrees = covisibility.sum(axis=1)
    covisible = np.flatnonzero(degrees > 0)
    normalized_lambda2 = 0.0
    raw_lambda2 = 0.0
    component_count = 0
    if len(covisible) > 0:
        active_graph = covisibility[np.ix_(covisible, covisible)]
        component_count = _connected_components(active_graph)
        if len(covisible) > 1:
            active_degrees = active_graph.sum(axis=1)
            inverse_sqrt = np.diag(1.0 / np.sqrt(active_degrees))
            normalized_laplacian = np.eye(len(covisible)) - inverse_sqrt @ active_graph @ inverse_sqrt
            raw_laplacian = np.diag(active_degrees) - active_graph
            normalized_lambda2 = float(max(0.0, np.linalg.eigvalsh(normalized_laplacian)[1]))
            raw_lambda2 = float(max(0.0, np.linalg.eigvalsh(raw_laplacian)[1]))

    multi_view_points = sum(length >= 2 for length in track_lengths)
    point_count = len(reconstruction.points3D)
    finite_errors = [error for error in errors if np.isfinite(error) and error >= 0]
    camera_models = sorted({camera.model.name for camera in reconstruction.cameras.values()})
    return {
        "registered_images": sum(bool(image.registered) for image in reconstruction.images.values()),
        "image_count": len(reconstruction.images),
        "camera_count": len(reconstruction.cameras),
        "camera_models": camera_models,
        "points3D": point_count,
        "observations": int(sum(observation_counts.values())),
        "observed_images": sum(count > 0 for count in observation_counts.values()),
        "covisible_images": int(len(covisible)),
        "covisibility_components": component_count,
        "normalized_covisibility_lambda2": normalized_lambda2,
        "raw_covisibility_lambda2": raw_lambda2,
        "multi_view_points": multi_view_points,
        "multi_view_point_fraction": multi_view_points / max(point_count, 1),
        "min_2d_coverage": float(min(coverage)) if coverage else 0.0,
        "median_2d_coverage": float(np.median(coverage)) if coverage else 0.0,
        "median_reproj_error": (
            float(np.median(computed_reprojection_errors))
            if computed_reprojection_errors
            else None
        ),
        "median_stored_reproj_error": (
            float(np.median(finite_errors)) if finite_errors else None
        ),
        "median_focal_length_x": (
            float(np.median(focal_lengths_x)) if focal_lengths_x else None
        ),
        "median_focal_length_y": (
            float(np.median(focal_lengths_y)) if focal_lengths_y else None
        ),
        "median_normalized_focal_x": (
            float(np.median(normalized_focal_lengths_x))
            if normalized_focal_lengths_x
            else None
        ),
        "median_normalized_focal_y": (
            float(np.median(normalized_focal_lengths_y))
            if normalized_focal_lengths_y
            else None
        ),
        "median_horizontal_fov_degrees": (
            float(np.median(horizontal_fields_of_view))
            if horizontal_fields_of_view
            else None
        ),
        "median_vertical_fov_degrees": (
            float(np.median(vertical_fields_of_view))
            if vertical_fields_of_view
            else None
        ),
        "finite_geometry": finite,
    }


def tracked_geometry_reasons(
    stats: dict[str, Any],
    expected_images: int,
    candidate_budget: int,
) -> tuple[list[str], dict[str, float | int | bool]]:
    """Return scene-independent reasons that a tracked candidate is unreliable."""

    yield_ratio = float(stats["points3D"]) / max(candidate_budget, 1)
    active_fraction = float(stats["covisible_images"]) / max(expected_images, 1)
    reasons = []
    if int(stats["registered_images"]) != expected_images:
        reasons.append("registered_images")
    if int(stats["image_count"]) != expected_images:
        reasons.append("image_count")
    if int(stats["camera_count"]) != 1:
        reasons.append("shared_camera")
    if stats["camera_models"] != ["SIMPLE_PINHOLE"]:
        reasons.append("camera_model")
    if not bool(stats["finite_geometry"]):
        reasons.append("nonfinite_geometry")
    if int(stats["points3D"]) == 0:
        reasons.append("empty_geometry")
    if float(stats["median_2d_coverage"]) < MIN_MEDIAN_COVERAGE:
        reasons.append("coverage")
    if float(stats["multi_view_point_fraction"]) < 0.95:
        reasons.append("insufficient_multiview_support")
    if active_fraction < MIN_ACTIVE_VIEW_FRACTION:
        reasons.append("active_views")
    if int(stats["covisible_images"]) < expected_images and yield_ratio < MIN_TRACK_YIELD:
        reasons.append("incomplete_active_views+low_track_yield")
    if int(stats["covisibility_components"]) > 1:
        reasons.append("disconnected_covisibility")
    if (
        yield_ratio < MIN_TRACK_YIELD
        and float(stats["normalized_covisibility_lambda2"]) < MIN_NORMALIZED_COVISIBILITY
    ):
        reasons.append("low_track_yield+weak_covisibility")
    diagnostics: dict[str, float | int | bool] = {
        "candidate_budget": candidate_budget,
        "track_yield": yield_ratio,
        "active_view_fraction": active_fraction,
        "passes": not reasons,
    }
    return reasons, diagnostics


def dense_geometry_reasons(
    stats: dict[str, Any], expected_images: int
) -> list[str]:
    """Validate a dense feed-forward candidate without imposing tracked-point semantics."""

    reasons = []
    if int(stats["registered_images"]) != expected_images:
        reasons.append("registered_images")
    if int(stats["image_count"]) != expected_images:
        reasons.append("image_count")
    if int(stats["camera_count"]) != expected_images:
        reasons.append("per_frame_cameras")
    if stats["camera_models"] != ["PINHOLE"]:
        reasons.append("camera_model")
    if int(stats["observed_images"]) != expected_images:
        reasons.append("observed_images")
    if int(stats["points3D"]) == 0:
        reasons.append("empty_geometry")
    if not bool(stats["finite_geometry"]):
        reasons.append("nonfinite_geometry")
    if float(stats["min_2d_coverage"]) < MIN_MEDIAN_COVERAGE:
        reasons.append("coverage")
    if int(stats["observations"]) > FALLBACK_MAX_POINTS:
        reasons.append("sampling_cap")
    return reasons


def calibration_refinement_reasons(
    preba_stats: dict[str, Any], ba_stats: dict[str, Any]
) -> tuple[list[str], dict[str, float | bool | None]]:
    """Flag an ambiguous BA refinement after a large, unresolved focal jump.

    This compares two states from the same VGGT tracking run.  It does not use
    a scene identity, ground-truth camera, or external focal-length prior.
    Large focal refinement alone is not rejected: the refined candidate must
    also retain a sizeable live reprojection residual (or have no measurable
    residual), which distinguishes useful BA refinement from an unstable
    calibration basin.
    """

    pre_focal_x = preba_stats.get("median_focal_length_x")
    pre_focal_y = preba_stats.get("median_focal_length_y")
    ba_focal_x = ba_stats.get("median_focal_length_x")
    ba_focal_y = ba_stats.get("median_focal_length_y")
    focal_values = (pre_focal_x, pre_focal_y, ba_focal_x, ba_focal_y)
    if any(
        value is None
        or not math.isfinite(float(value))
        or float(value) <= 0.0
        for value in focal_values
    ):
        return ["invalid_focal_calibration"], {
            "focal_drift_factor": None,
            "ba_median_reprojection_error": ba_stats.get("median_reproj_error"),
            "passes": False,
        }

    scale_x = float(ba_focal_x) / float(pre_focal_x)
    scale_y = float(ba_focal_y) / float(pre_focal_y)
    drift_factor = max(scale_x, 1.0 / scale_x, scale_y, 1.0 / scale_y)
    ba_reprojection = ba_stats.get("median_reproj_error")
    residual_unresolved = ba_reprojection is None or not math.isfinite(
        float(ba_reprojection)
    ) or float(ba_reprojection) > MAX_STABLE_REPROJECTION_WITH_LARGE_FOCAL_DRIFT
    unstable = (
        drift_factor > MAX_STABLE_BA_FOCAL_DRIFT_FACTOR
        and residual_unresolved
    )
    reasons = ["unstable_focal_refinement"] if unstable else []
    return reasons, {
        "focal_scale_x": scale_x,
        "focal_scale_y": scale_y,
        "focal_drift_factor": drift_factor,
        "ba_median_reprojection_error": ba_reprojection,
        "large_focal_drift": drift_factor > MAX_STABLE_BA_FOCAL_DRIFT_FACTOR,
        "residual_unresolved": residual_unresolved,
        "passes": not reasons,
    }


def preba_dense_camera_consensus(
    preba_path: Path,
    dense_path: Path,
    preba_stats: dict[str, Any],
    dense_stats: dict[str, Any],
) -> tuple[list[str], dict[str, float | int | bool | None]]:
    """Compare tracked PreBA and feed-forward cameras without an external reference.

    Pairwise camera-center distance shape and relative rotations are invariant
    to the global similarity gauge.  Focals are normalized by image dimensions.
    Dense is preferred only when all three camera signals agree and its spatial
    support materially improves on PreBA.  No scene identity, ground truth, old
    reconstruction, or external focal-length prior enters this comparison.
    """

    preba = pycolmap.Reconstruction(str(preba_path))
    dense = pycolmap.Reconstruction(str(dense_path))
    preba_images = {image.name: image for image in preba.images.values()}
    dense_images = {image.name: image for image in dense.images.values()}
    names = sorted(preba_images)
    reasons: list[str] = []
    if names != sorted(dense_images):
        reasons.append("image_names")
    if len(names) < 2:
        reasons.append("insufficient_views")
    if reasons:
        return reasons, {
            "matched_images": len(set(preba_images) & set(dense_images)),
            "center_log_shape_p90": None,
            "relative_rotation_p90_degrees": None,
            "log_focal_p90": None,
            "passes": False,
        }

    preba_centers = []
    dense_centers = []
    preba_rotations = []
    dense_rotations = []
    focal_log_differences = []
    finite = True
    for name in names:
        preba_image = preba_images[name]
        dense_image = dense_images[name]
        preba_rotation = np.asarray(
            preba_image.cam_from_world.rotation.matrix(), dtype=np.float64
        )
        dense_rotation = np.asarray(
            dense_image.cam_from_world.rotation.matrix(), dtype=np.float64
        )
        preba_translation = np.asarray(
            preba_image.cam_from_world.translation, dtype=np.float64
        )
        dense_translation = np.asarray(
            dense_image.cam_from_world.translation, dtype=np.float64
        )
        preba_centers.append(-preba_rotation.T @ preba_translation)
        dense_centers.append(-dense_rotation.T @ dense_translation)
        preba_rotations.append(preba_rotation)
        dense_rotations.append(dense_rotation)

        preba_camera = preba.cameras[preba_image.camera_id]
        dense_camera = dense.cameras[dense_image.camera_id]
        normalized_focals = (
            float(preba_camera.focal_length_x) / float(preba_camera.width),
            float(preba_camera.focal_length_y) / float(preba_camera.height),
            float(dense_camera.focal_length_x) / float(dense_camera.width),
            float(dense_camera.focal_length_y) / float(dense_camera.height),
        )
        finite = finite and bool(
            np.all(np.isfinite(preba_rotation))
            and np.all(np.isfinite(dense_rotation))
            and np.all(np.isfinite(preba_translation))
            and np.all(np.isfinite(dense_translation))
            and all(math.isfinite(value) and value > 0.0 for value in normalized_focals)
        )
        if all(math.isfinite(value) and value > 0.0 for value in normalized_focals):
            preba_focal_x, preba_focal_y, dense_focal_x, dense_focal_y = normalized_focals
            focal_log_differences.extend(
                (
                    abs(math.log(preba_focal_x / dense_focal_x)),
                    abs(math.log(preba_focal_y / dense_focal_y)),
                )
            )

    if not finite or not focal_log_differences:
        return ["nonfinite_camera_geometry"], {
            "matched_images": len(names),
            "center_log_shape_p90": None,
            "relative_rotation_p90_degrees": None,
            "log_focal_p90": None,
            "passes": False,
        }

    preba_centers_array = np.asarray(preba_centers)
    dense_centers_array = np.asarray(dense_centers)
    pairwise_preba = []
    pairwise_dense = []
    relative_rotation_errors = []
    for left in range(len(names)):
        for right in range(left + 1, len(names)):
            pairwise_preba.append(
                float(np.linalg.norm(preba_centers_array[left] - preba_centers_array[right]))
            )
            pairwise_dense.append(
                float(np.linalg.norm(dense_centers_array[left] - dense_centers_array[right]))
            )
            preba_relative = preba_rotations[right] @ preba_rotations[left].T
            dense_relative = dense_rotations[right] @ dense_rotations[left].T
            rotation_delta = preba_relative @ dense_relative.T
            cosine = float(np.clip((np.trace(rotation_delta) - 1.0) / 2.0, -1.0, 1.0))
            relative_rotation_errors.append(float(np.degrees(np.arccos(cosine))))

    pairwise_preba_array = np.asarray(pairwise_preba, dtype=np.float64)
    pairwise_dense_array = np.asarray(pairwise_dense, dtype=np.float64)
    if np.any(pairwise_preba_array <= 1e-12) or np.any(pairwise_dense_array <= 1e-12):
        return ["degenerate_camera_baseline"], {
            "matched_images": len(names),
            "center_log_shape_p90": None,
            "relative_rotation_p90_degrees": None,
            "log_focal_p90": None,
            "passes": False,
        }

    log_distance_ratios = np.log(pairwise_dense_array / pairwise_preba_array)
    log_distance_scale = float(np.median(log_distance_ratios))
    center_log_shape_errors = np.abs(log_distance_ratios - log_distance_scale)
    relative_rotation_errors_array = np.asarray(relative_rotation_errors)
    focal_log_differences_array = np.asarray(focal_log_differences)
    center_log_shape_p90 = float(np.quantile(center_log_shape_errors, 0.90))
    center_log_shape_max = float(np.max(center_log_shape_errors))
    relative_rotation_p90 = float(np.quantile(relative_rotation_errors_array, 0.90))
    relative_rotation_max = float(np.max(relative_rotation_errors_array))
    log_focal_p90 = float(np.quantile(focal_log_differences_array, 0.90))
    log_focal_max = float(np.max(focal_log_differences_array))
    min_coverage_gain = float(dense_stats["min_2d_coverage"]) - float(
        preba_stats["min_2d_coverage"]
    )
    median_coverage_gain = float(dense_stats["median_2d_coverage"]) - float(
        preba_stats["median_2d_coverage"]
    )

    if (
        center_log_shape_p90 > MAX_PREBA_DENSE_CENTER_LOG_SHAPE_P90
        or center_log_shape_max > MAX_PREBA_DENSE_CENTER_LOG_SHAPE_MAX
    ):
        reasons.append("camera_center_shape")
    if (
        relative_rotation_p90 > MAX_PREBA_DENSE_RELATIVE_ROTATION_P90_DEGREES
        or relative_rotation_max > MAX_PREBA_DENSE_RELATIVE_ROTATION_MAX_DEGREES
    ):
        reasons.append("relative_rotation")
    if (
        log_focal_p90 > MAX_PREBA_DENSE_LOG_FOCAL_P90
        or log_focal_max > MAX_PREBA_DENSE_LOG_FOCAL_MAX
    ):
        reasons.append("focal_calibration")
    if (
        min_coverage_gain < MIN_PREBA_DENSE_COVERAGE_GAIN
        or median_coverage_gain < MIN_PREBA_DENSE_COVERAGE_GAIN
    ):
        reasons.append("insufficient_dense_coverage_gain")
    return reasons, {
        "matched_images": len(names),
        "log_distance_scale": log_distance_scale,
        "center_log_shape_p90": center_log_shape_p90,
        "center_log_shape_max": center_log_shape_max,
        "relative_rotation_p90_degrees": relative_rotation_p90,
        "relative_rotation_max_degrees": relative_rotation_max,
        "log_focal_p90": log_focal_p90,
        "log_focal_max": log_focal_max,
        "min_2d_coverage_gain": min_coverage_gain,
        "median_2d_coverage_gain": median_coverage_gain,
        "passes": not reasons,
    }


def fallback_anchor_indexes(frame_count: int) -> list[int]:
    """Choose at most four uniformly spaced cyclic reference-frame hypotheses."""

    if frame_count <= 0:
        raise ValueError("frame_count must be positive")
    count = min(frame_count, FALLBACK_ANCHOR_HYPOTHESES)
    return sorted({index * frame_count // count for index in range(count)})


def validate_query_budget(path: Path, expected_images: int) -> dict[str, Any]:
    report = json.loads(path.read_text(encoding="utf-8"))
    records = report.get("initial_queries")
    selected_counts = (
        [record.get("selected_query_points") for record in records]
        if isinstance(records, list) and all(isinstance(record, dict) for record in records)
        else None
    )
    expected_total = expected_images * MAX_QUERY_POINTS
    tracks_before_cap = report.get("tracks_before_output_cap")
    tracks_after_cap = report.get("tracks_after_output_cap")
    checks = {
        "strict_query_budget": report.get("strict_query_budget") is True,
        "spatial_balanced": report.get("query_budget_policy") == "spatial_balanced",
        "all_frames_temporal": report.get("initial_query_frame_indexes") == list(range(expected_images)),
        "all_frames_requested": report.get("requested_query_frame_num") == expected_images,
        "per_frame_cap": report.get("max_query_points_per_frame") == MAX_QUERY_POINTS,
        "each_frame_realized": selected_counts == [MAX_QUERY_POINTS] * expected_images,
        "tracker_budget": report.get("tracker_max_frame_query_products") == TRACKER_MAX_POINTS,
        "total_budget": report.get("initial_selected_query_points_total") == expected_total,
        "no_supplemental_queries": (
            report.get("supplemental_queries_enabled") is False
            and report.get("supplemental_query_count") == 0
        ),
        "output_cap": report.get("max_output_points") == expected_total,
        "output_cap_realized": (
            type(tracks_after_cap) is int and 0 < tracks_after_cap <= expected_total
        ),
        "output_cap_monotonic": (
            type(tracks_before_cap) is int
            and type(tracks_after_cap) is int
            and tracks_before_cap >= tracks_after_cap
        ),
        "ground_truth_free": report.get("ground_truth_used") is False,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"VGGT query-budget validation failed: {failed}")
    return {"report": report, "checks": checks, "all_checks_pass": True}


def validate_fallback_query_budget(
    path: Path, expected_images: int, anchor_index: int
) -> dict[str, Any]:
    """Validate the realized cyclic-temporal tracked fallback protocol."""

    report = json.loads(path.read_text(encoding="utf-8"))
    initial_indexes = report.get("initial_query_frame_indexes")
    initial_queries = report.get("initial_queries")
    selected_counts = (
        [record.get("selected_query_points") for record in initial_queries]
        if isinstance(initial_queries, list)
        and all(isinstance(record, dict) for record in initial_queries)
        else []
    )
    realized_initial_indexes = (
        [record.get("frame_index") for record in initial_queries]
        if isinstance(initial_queries, list)
        and all(isinstance(record, dict) for record in initial_queries)
        else []
    )
    expected_names = [f"{index:03d}.png" for index in range(expected_images)]
    expected_load_order = expected_names[anchor_index:] + expected_names[:anchor_index]
    tracks_after_cap = report.get("tracks_after_output_cap")
    tracks_before_cap = report.get("tracks_before_output_cap")
    checks = {
        "protocol": report.get("protocol") == "tracked_ba_cyclic_anchor_fallback",
        "official_commit": report.get("official_vggt_commit") == EXPECTED_VGGT_COMMIT,
        "ground_truth_free": report.get("ground_truth_used") is False,
        "no_external_camera_or_focal": (
            report.get("external_camera_or_focal_input_used") is False
        ),
        "seed": report.get("seed") == SEED,
        "frame_count": report.get("num_frames") == expected_images,
        "all_frames_requested": report.get("requested_query_frame_num") == expected_images,
        "all_initial_frames_unique": (
            isinstance(initial_indexes, list)
            and len(initial_indexes) == expected_images
            and sorted(initial_indexes) == list(range(expected_images))
        ),
        "cyclic_temporal_order": (
            initial_indexes == list(range(expected_images))
            and realized_initial_indexes == list(range(expected_images))
            and all(record.get("phase") == "initial" for record in initial_queries)
            and report.get("query_frame_order_policy") == "cyclic_temporal"
        ),
        "canonical_image_order": report.get("canonical_image_order") == expected_names,
        "cyclic_load_order": report.get("vggt_load_order") == expected_load_order,
        "per_frame_cap": report.get("max_query_points_per_frame") == FALLBACK_MAX_QUERY_POINTS,
        "realized_query_caps": (
            len(selected_counts) == expected_images
            and all(
                type(count) is int and 0 < count <= FALLBACK_MAX_QUERY_POINTS
                for count in selected_counts
            )
        ),
        "random_combined_pool": (
            report.get("query_budget_policy") == "random_combined_detector_pool"
        ),
        "tracker_budget": (
            report.get("tracker_max_frame_query_products") == TRACKER_MAX_POINTS
        ),
        "supplemental_enabled": report.get("supplemental_queries_enabled") is True,
        "fine_tracking": report.get("fine_tracking") is True,
        "output_cap": report.get("max_output_points") == FALLBACK_MAX_POINTS,
        "output_cap_realized": (
            type(tracks_after_cap) is int and 0 < tracks_after_cap <= FALLBACK_MAX_POINTS
        ),
        "output_cap_monotonic": (
            type(tracks_before_cap) is int
            and type(tracks_after_cap) is int
            and tracks_before_cap >= tracks_after_cap
        ),
        "anchor": report.get("anchor_index") == anchor_index,
        "shared_camera": report.get("shared_camera") is True,
        "camera_type": report.get("camera_type") == "SIMPLE_PINHOLE",
        "bundle_adjustment": report.get("bundle_adjustment") is True,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"Fallback query-budget validation failed: {failed}")
    return {"report": report, "checks": checks, "all_checks_pass": True}


def validate_vggt_checkout(vggt_root: Path) -> str:
    demo = vggt_root / "demo_colmap.py"
    if not demo.is_file():
        raise FileNotFoundError(f"VGGT demo not found: {demo}")
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=vggt_root, check=True, capture_output=True, text=True
    ).stdout.strip()
    if head != EXPECTED_VGGT_COMMIT:
        raise ValueError(f"VGGT must be at {EXPECTED_VGGT_COMMIT}; found {head}")
    dirty = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=vggt_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if dirty:
        raise ValueError("VGGT checkout has modifications or untracked files; use a clean official checkout")
    return head


def validate_vggt_runtime_record(record: object) -> dict[str, str]:
    """Validate the separate VGGT environment before any fallback can run."""

    if not isinstance(record, dict) or not all(
        isinstance(record.get(key), str)
        for key in (
            "cv2",
            "numpy",
            "opencv_python",
            "plyfile",
            "torch",
            "torchvision",
            "cuda",
            "cudnn",
        )
    ):
        raise ValueError("VGGT runtime probe returned an invalid version record")
    runtime = {
        key: record[key]
        for key in (
            "cv2",
            "numpy",
            "opencv_python",
            "plyfile",
            "torch",
            "torchvision",
            "cuda",
            "cudnn",
        )
    }
    if runtime["numpy"] != EXPECTED_VGGT_NUMPY_VERSION:
        raise ValueError(
            f"VGGT NumPy must be {EXPECTED_VGGT_NUMPY_VERSION}; found {runtime['numpy']}"
        )
    if runtime["cv2"] != EXPECTED_VGGT_CV2_VERSION:
        raise ValueError(f"VGGT cv2 must be {EXPECTED_VGGT_CV2_VERSION}; found {runtime['cv2']}")
    if runtime["opencv_python"] != EXPECTED_VGGT_OPENCV_DISTRIBUTION_VERSION:
        raise ValueError(
            "VGGT opencv-python must be "
            f"{EXPECTED_VGGT_OPENCV_DISTRIBUTION_VERSION}; found {runtime['opencv_python']}"
        )
    if runtime["plyfile"] != EXPECTED_VGGT_PLYFILE_VERSION:
        raise ValueError(
            f"VGGT plyfile must be {EXPECTED_VGGT_PLYFILE_VERSION}; found {runtime['plyfile']}"
        )
    if runtime["torch"] != EXPECTED_VGGT_TORCH_VERSION:
        raise ValueError(
            f"VGGT torch must be {EXPECTED_VGGT_TORCH_VERSION}; found {runtime['torch']}"
        )
    if runtime["torchvision"] != EXPECTED_VGGT_TORCHVISION_VERSION:
        raise ValueError(
            "VGGT torchvision must be "
            f"{EXPECTED_VGGT_TORCHVISION_VERSION}; found {runtime['torchvision']}"
        )
    if runtime["cuda"] != EXPECTED_VGGT_CUDA_VERSION:
        raise ValueError(
            f"VGGT CUDA runtime must be {EXPECTED_VGGT_CUDA_VERSION}; found {runtime['cuda']}"
        )
    if runtime["cudnn"] != EXPECTED_VGGT_CUDNN_VERSION:
        raise ValueError(
            f"VGGT cuDNN must be {EXPECTED_VGGT_CUDNN_VERSION}; found {runtime['cudnn']}"
        )
    return runtime


def validate_vggt_runtime(python: str, vggt_root: Path) -> dict[str, str]:
    """Import the tracked VGGT path and verify versions without writing the checkout."""

    prefix = "GS2CI_VGGT_RUNTIME="
    probe_code = (
        "import cv2, demo_colmap, importlib.metadata, json, numpy, pycolmap, torch, torchvision; "
        f"print('{prefix}' + json.dumps({{"
        "'cv2': cv2.__version__, 'numpy': numpy.__version__, "
        "'opencv_python': importlib.metadata.version('opencv-python'), "
        "'plyfile': importlib.metadata.version('plyfile'), "
        "'torch': importlib.metadata.version('torch'), "
        "'torchvision': importlib.metadata.version('torchvision'), "
        "'cuda': str(torch.version.cuda or ''), "
        "'cudnn': str(torch.backends.cudnn.version() or '')"
        "}, sort_keys=True))"
    )
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH")
    env.update(
        {
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": str(vggt_root)
            + (os.pathsep + existing_pythonpath if existing_pythonpath else ""),
        }
    )
    probe = subprocess.run(
        [python, "-c", probe_code],
        cwd=vggt_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode != 0:
        detail = (probe.stdout + probe.stderr).strip().splitlines()
        raise RuntimeError(
            "VGGT Python cannot import the tracked demo pipeline"
            + (f": {detail[-1]}" if detail else "")
        )
    runtime_lines = [
        line[len(prefix) :] for line in probe.stdout.splitlines() if line.startswith(prefix)
    ]
    if len(runtime_lines) != 1:
        raise RuntimeError("VGGT Python runtime probe did not return one canonical record")
    try:
        record = json.loads(runtime_lines[0])
    except json.JSONDecodeError as error:
        raise RuntimeError("VGGT Python runtime probe returned invalid JSON") from error
    return validate_vggt_runtime_record(record)


def run_command(
    command: list[str],
    cwd: Path,
    log_path: Path,
    gpu: str,
    extra_environment: dict[str, str],
    label: str,
) -> None:
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH")
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": gpu,
            "PYTHONHASHSEED": "0",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "PYTHONUNBUFFERED": "1",
            "PYTHONPATH": str(cwd) + (os.pathsep + existing_pythonpath if existing_pythonpath else ""),
            **extra_environment,
        }
    )
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n[{label}]\n[command] " + shlex.join(command) + "\n")
        log.flush()
        subprocess.run(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, text=True)


def remove_path(path: Path) -> None:
    """Remove one exact transaction path without following directory symlinks."""

    if not path.exists() and not path.is_symlink():
        return
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


def publication_paths(data: Path) -> list[tuple[Path, Path, Path]]:
    """Return (target, staged, backup) paths for the initialization transaction."""

    scene = data / "vggt"
    return [
        (data / "sparse", data / ".sparse.new", data / ".sparse.backup"),
        (
            scene / "query_budget.json",
            scene / ".query_budget.json.new",
            scene / ".query_budget.json.backup",
        ),
        (
            data / "vggt_selector.json",
            data / ".vggt_selector.json.new",
            data / ".vggt_selector.json.backup",
        ),
        (scene / "vggt.log", scene / ".vggt.log.new", scene / ".vggt.log.backup"),
    ]


def publication_state_paths(data: Path) -> tuple[Path, Path]:
    return data / ".vggt_publication_state.json", data / ".vggt_publication_state.json.tmp"


def write_publication_state(data: Path, state: str, old_exists: list[bool]) -> None:
    marker, marker_tmp = publication_state_paths(data)
    marker_tmp.write_text(
        json.dumps(
            {"schema_version": 1, "state": state, "old_exists": old_exists},
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    marker_tmp.replace(marker)


def restore_stale_publication(data: Path) -> None:
    """Conservatively restore the previous complete output after an interrupted swap."""

    paths = publication_paths(data)
    marker, marker_tmp = publication_state_paths(data)
    state_record = None
    if marker.is_file():
        try:
            loaded = json.loads(marker.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                state_record = loaded
        except (json.JSONDecodeError, OSError):
            state_record = None

    if state_record is not None and state_record.get("state") == "committed":
        for _, _, backup in paths:
            remove_path(backup)
    elif state_record is not None:
        old_exists = state_record.get("old_exists")
        if not (
            isinstance(old_exists, list)
            and len(old_exists) == len(paths)
            and all(isinstance(value, bool) for value in old_exists)
        ):
            old_exists = [backup.exists() or backup.is_symlink() for _, _, backup in paths]
        for (target, _, backup), had_old in zip(paths, old_exists):
            if had_old and (backup.exists() or backup.is_symlink()):
                remove_path(target)
                backup.replace(target)
            elif not had_old:
                remove_path(target)
            remove_path(backup)
    elif any(backup.exists() or backup.is_symlink() for _, _, backup in paths):
        for target, _, backup in paths:
            if backup.exists() or backup.is_symlink():
                remove_path(target)
                backup.replace(target)
    for _, staged, _ in paths:
        remove_path(staged)
    remove_path(marker)
    remove_path(marker_tmp)


def publish_initialization(
    data: Path,
    selected_source: Path,
    selected_query_source: Path,
    selector_report: dict[str, object],
    run_log: Path,
) -> None:
    """Stage on the destination filesystem, then swap all public outputs with rollback."""

    paths = publication_paths(data)
    marker, marker_tmp = publication_state_paths(data)
    if any(
        staged.exists() or staged.is_symlink() or backup.exists() or backup.is_symlink()
        for _, staged, backup in paths
    ) or any(path.exists() or path.is_symlink() for path in (marker, marker_tmp)):
        raise RuntimeError("Stale VGGT publication transaction detected; rerun with --overwrite")
    sparse_stage = paths[0][1]
    query_stage = paths[1][1]
    selector_stage = paths[2][1]
    log_stage = paths[3][1]
    try:
        # Official VGGT may leave an intermediate points.ply beside the final
        # COLMAP model.  It is not consumed by GS2CI and can describe a
        # different pre-BA point set, so never publish it as finalized sparse.
        shutil.copytree(
            selected_source,
            sparse_stage,
            ignore=shutil.ignore_patterns("points.ply"),
        )
        shutil.copy2(selected_query_source, query_stage)
        selector_stage.write_text(
            json.dumps(selector_report, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        shutil.copy2(run_log, log_stage)
    except Exception:
        for _, staged, _ in paths:
            remove_path(staged)
        raise

    moved_backups: list[tuple[Path, Path]] = []
    published_targets: list[Path] = []
    old_exists = [target.exists() or target.is_symlink() for target, _, _ in paths]
    try:
        write_publication_state(data, "preparing", old_exists)
        for target, _, backup in paths:
            if target.exists() or target.is_symlink():
                target.replace(backup)
                moved_backups.append((target, backup))
        for target, staged, _ in paths:
            staged.replace(target)
            published_targets.append(target)
        write_publication_state(data, "committed", old_exists)
    except Exception:
        for target in reversed(published_targets):
            remove_path(target)
        for target, backup in reversed(moved_backups):
            if backup.exists() or backup.is_symlink():
                backup.replace(target)
        for _, staged, _ in paths:
            remove_path(staged)
        remove_path(marker)
        remove_path(marker_tmp)
        raise
    else:
        for _, backup in moved_backups:
            remove_path(backup)
        remove_path(marker)
        remove_path(marker_tmp)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Prepared GS2CI scene directory")
    parser.add_argument("--vggt-root", type=Path, required=True, help="Clean official facebookresearch/vggt checkout")
    parser.add_argument("--python", default=sys.executable, help="Python executable for VGGT")
    parser.add_argument("--model", default="facebook/VGGT-1B", help="VGGT model ID, directory, or model.pt file")
    parser.add_argument("--tracker-model", type=Path, help="Optional local vggsfm_v2_tracker.pt")
    parser.add_argument(
        "--expected-proxy-mode",
        choices=PROXY_MODES,
        required=True,
        help="Require and verify the VGGT input initialization selected during data preparation",
    )
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--grid-size", type=int, choices=(16,), default=16)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def run_initialization(
    args: argparse.Namespace,
    data: Path,
    vggt_root: Path,
    launcher: Path,
    fallback_launcher: Path,
    dense_exporter: Path,
    images: Path,
    expected_images: int,
    vggt_commit: str,
    vggt_runtime: dict[str, str],
    input_preparation: dict[str, object],
) -> dict[str, object]:
    """Run candidate validation in a temporary workspace and publish one model."""

    implementation_provenance = capture_implementation_provenance(
        launcher, fallback_launcher, dense_exporter
    )
    weight_provenance = {
        "vggt_model": source_provenance(args.model, "facebook/VGGT-1B"),
        "vggsfm_tracker": source_provenance(
            args.tracker_model, "official VGGT vggsfm_v2_tracker.pt loader"
        ),
        "keypoint_detectors": "official VGGT ALIKED and SuperPoint loaders",
    }
    extra_environment = {"GS2CI_VGGT_MODEL": args.model}
    if args.tracker_model is not None:
        extra_environment["GS2CI_VGGSFM_TRACKER"] = str(args.tracker_model.resolve())

    with tempfile.TemporaryDirectory(prefix="gs2ci-vggt-") as temporary:
        workspace = Path(temporary)
        log_path = workspace / "vggt.log"
        log_path.write_text("", encoding="utf-8")
        primary_scene = workspace / "primary"
        primary_scene.mkdir()
        (primary_scene / "images").symlink_to(images, target_is_directory=True)
        preba = primary_scene / "sparse_preba"
        ba = primary_scene / "sparse_ba"
        transient = primary_scene / "sparse"
        primary_query_budget = primary_scene / "query_budget.json"

        command = [
            args.python,
            str(launcher),
            "--scene_dir",
            str(primary_scene),
            "--seed",
            str(SEED),
            "--use_ba",
            "--shared_camera",
            "--query_frame_num",
            str(expected_images),
            "--max_query_pts",
            str(MAX_QUERY_POINTS),
        ]
        primary_failure = None
        try:
            run_command(
                command,
                vggt_root,
                log_path,
                args.gpu,
                extra_environment,
                "primary_strict_tracked_ba",
            )
        except subprocess.CalledProcessError as error:
            primary_failure = f"exit_{error.returncode}"

        preba_stats = None
        ba_stats = None
        retention = None
        primary_selection = None
        primary_selection_reasons: list[str] = []
        primary_geometry_reasons = [primary_failure or "incomplete_primary_output"]
        primary_geometry_diagnostics = None
        preba_geometry_reasons = None
        preba_geometry_diagnostics = None
        ba_geometry_reasons = None
        ba_geometry_diagnostics = None
        calibration_reasons: list[str] = []
        calibration_diagnostics = None
        force_dense_fallback = False
        primary_budget_validation = None
        primary_budget_report = None
        selected_source: Path | None = None
        selected_query_source: Path | None = None
        selected = None
        selected_protocol = None
        dense_consensus_requested = False
        dense_consensus_reasons: list[str] | None = None
        dense_consensus_diagnostics: dict[str, Any] | None = None

        if (
            primary_failure is None
            and sparse_complete(preba)
            and sparse_complete(transient)
            and primary_query_budget.is_file()
        ):
            try:
                transient.rename(ba)
                primary_budget_validation = validate_query_budget(
                    primary_query_budget, expected_images
                )
                primary_budget_report = primary_budget_validation["report"]
                preba_stats = audit_sparse(preba, args.grid_size)
                ba_stats = audit_sparse(ba, args.grid_size)
                retention = float(ba_stats["points3D"]) / max(
                    float(preba_stats["points3D"]), 1.0
                )
                if int(ba_stats["registered_images"]) < expected_images:
                    primary_selection_reasons.append("registered_images")
                if float(ba_stats["median_2d_coverage"]) < MIN_MEDIAN_COVERAGE:
                    primary_selection_reasons.append("coverage")
                if retention < 0.10:
                    primary_selection_reasons.append("retention")
                ba_reprojection = ba_stats["median_reproj_error"]
                if retention < 0.35 and (
                    ba_reprojection is None or float(ba_reprojection) > 0.80
                ):
                    primary_selection_reasons.append("retention+reprojection")
                primary_candidate_budget = int(primary_budget_report["tracks_after_output_cap"])
                preba_geometry_reasons, preba_geometry_diagnostics = tracked_geometry_reasons(
                    preba_stats, expected_images, primary_candidate_budget
                )
                ba_geometry_reasons, ba_geometry_diagnostics = tracked_geometry_reasons(
                    ba_stats, expected_images, primary_candidate_budget
                )
                calibration_reasons, calibration_diagnostics = (
                    calibration_refinement_reasons(preba_stats, ba_stats)
                )
                if calibration_reasons:
                    if not preba_geometry_reasons:
                        # BA refinement is ambiguous, but the same-run PreBA
                        # still has structurally acceptable tracked support.
                        # Keep it as a safe provisional state, then ask the
                        # independent dense branch to confirm its calibration.
                        primary_selection = "preBA"
                        primary_selection_reasons.extend(
                            f"BA_calibration:{reason}" for reason in calibration_reasons
                        )
                        primary_geometry_reasons = []
                        primary_geometry_diagnostics = {
                            **preba_geometry_diagnostics,
                            "calibration": calibration_diagnostics,
                            "selected_before_ambiguous_BA_refinement": True,
                        }
                        selected = "preBA"
                        selected_protocol = "primary_strict_tracked"
                        selected_source = preba
                        selected_query_source = primary_query_budget
                        dense_consensus_requested = True
                    else:
                        primary_selection = "rejected"
                        primary_geometry_reasons = [
                            *(f"calibration:{reason}" for reason in calibration_reasons),
                            *(f"preBA:{reason}" for reason in preba_geometry_reasons),
                        ]
                        primary_geometry_diagnostics = {
                            "calibration": calibration_diagnostics,
                            "BA": ba_geometry_diagnostics,
                            "preBA": preba_geometry_diagnostics,
                            "passes": False,
                        }
                        # Only an incompletely constrained, low-yield PreBA
                        # justifies bypassing further shared-camera retries.
                        # Other structural failures still receive the normal
                        # cyclic-anchor search before the dense last resort.
                        force_dense_fallback = (
                            "incomplete_active_views+low_track_yield"
                            in preba_geometry_reasons
                        )
                elif not primary_selection_reasons and not ba_geometry_reasons:
                    primary_selection = "BA"
                    primary_geometry_reasons = []
                    primary_geometry_diagnostics = ba_geometry_diagnostics
                    selected = "BA"
                    selected_protocol = "primary_strict_tracked"
                    selected_source = ba
                    selected_query_source = primary_query_budget
                elif not preba_geometry_reasons:
                    primary_selection = "preBA"
                    if not primary_selection_reasons:
                        primary_selection_reasons.extend(
                            f"BA_geometry:{reason}" for reason in ba_geometry_reasons
                        )
                    primary_geometry_reasons = []
                    primary_geometry_diagnostics = preba_geometry_diagnostics
                    selected = "preBA"
                    selected_protocol = "primary_strict_tracked"
                    selected_source = preba
                    selected_query_source = primary_query_budget
                else:
                    primary_selection = "rejected"
                    primary_geometry_reasons = [
                        *(f"BA:{reason}" for reason in ba_geometry_reasons),
                        *(f"preBA:{reason}" for reason in preba_geometry_reasons),
                    ]
                    primary_geometry_diagnostics = {
                        "BA": ba_geometry_diagnostics,
                        "preBA": preba_geometry_diagnostics,
                        "passes": False,
                    }
            except (json.JSONDecodeError, OSError, TypeError, ValueError, RuntimeError) as error:
                primary_failure = f"invalid_output:{type(error).__name__}"
                primary_geometry_reasons = [primary_failure]
                primary_geometry_diagnostics = {"detail": str(error), "passes": False}

        fallback_attempts: list[dict[str, object]] = []
        valid_fallbacks: list[tuple[tuple[float, float, float, int], dict[str, object], Path, Path]] = []
        if selected_source is None and not force_dense_fallback:
            for anchor_index in fallback_anchor_indexes(expected_images):
                fallback_scene = workspace / f"tracked_fallback_anchor_{anchor_index:03d}"
                fallback_scene.mkdir()
                (fallback_scene / "images").symlink_to(images, target_is_directory=True)
                fallback_sparse = fallback_scene / "sparse"
                fallback_query = fallback_scene / "query_budget.json"
                fallback_command = [
                    args.python,
                    str(fallback_launcher),
                    "--scene_dir",
                    str(fallback_scene),
                    "--seed",
                    str(SEED),
                    "--use_ba",
                    "--shared_camera",
                    "--query_frame_num",
                    str(expected_images),
                    "--max_query_pts",
                    str(FALLBACK_MAX_QUERY_POINTS),
                    "--tracker_max_points",
                    str(TRACKER_MAX_POINTS),
                    "--max_points",
                    str(FALLBACK_MAX_POINTS),
                    "--anchor_index",
                    str(anchor_index),
                ]
                attempt: dict[str, object] = {"anchor_index": anchor_index}
                try:
                    run_command(
                        fallback_command,
                        vggt_root,
                        log_path,
                        args.gpu,
                        extra_environment,
                        f"tracked_fallback_anchor_{anchor_index}",
                    )
                except subprocess.CalledProcessError as error:
                    attempt.update({"status": "failed", "failure": f"exit_{error.returncode}"})
                    fallback_attempts.append(attempt)
                    continue
                if not sparse_complete(fallback_sparse) or not fallback_query.is_file():
                    attempt.update({"status": "failed", "failure": "incomplete_output"})
                    fallback_attempts.append(attempt)
                    continue
                try:
                    fallback_budget_validation = validate_fallback_query_budget(
                        fallback_query, expected_images, anchor_index
                    )
                except (json.JSONDecodeError, TypeError, ValueError) as error:
                    attempt.update(
                        {
                            "status": "failed",
                            "failure": "invalid_query_budget",
                            "detail": str(error),
                        }
                    )
                    fallback_attempts.append(attempt)
                    continue
                try:
                    fallback_stats = audit_sparse(fallback_sparse, args.grid_size)
                    fallback_candidate_budget = int(
                        fallback_budget_validation["report"]["tracks_after_output_cap"]
                    )
                    fallback_reasons, fallback_diagnostics = tracked_geometry_reasons(
                        fallback_stats, expected_images, fallback_candidate_budget
                    )
                except (OSError, TypeError, ValueError, RuntimeError) as error:
                    attempt.update(
                        {
                            "status": "failed",
                            "failure": "invalid_sparse_output",
                            "detail": str(error),
                        }
                    )
                    fallback_attempts.append(attempt)
                    continue
                attempt.update(
                    {
                        "status": "rejected" if fallback_reasons else "accepted",
                        "geometry": fallback_stats,
                        "diagnostics": fallback_diagnostics,
                        "reasons": fallback_reasons,
                        "query_budget": fallback_budget_validation["report"],
                        "query_budget_validation": fallback_budget_validation["checks"],
                    }
                )
                fallback_attempts.append(attempt)
                if not fallback_reasons:
                    score = (
                        float(fallback_stats["normalized_covisibility_lambda2"]),
                        float(fallback_stats["raw_covisibility_lambda2"]),
                        float(fallback_stats["median_2d_coverage"]),
                        int(fallback_stats["points3D"]),
                    )
                    attempt["selection_score"] = list(score)
                    valid_fallbacks.append((score, attempt, fallback_sparse, fallback_query))

            if valid_fallbacks:
                _, chosen_attempt, selected_source, selected_query_source = max(
                    valid_fallbacks, key=lambda candidate: candidate[0]
                )
                chosen_attempt["selected"] = True
                selected = f"tracked_BA_anchor_{chosen_attempt['anchor_index']}"
                selected_protocol = "multi_anchor_tracked_ba_fallback"

        dense_attempt = None
        if selected_source is None or dense_consensus_requested:
            dense_scene = workspace / "dense_feedforward_fallback"
            dense_scene.mkdir()
            (dense_scene / "images").symlink_to(images, target_is_directory=True)
            dense_sparse = dense_scene / "sparse"
            dense_command = [
                args.python,
                str(dense_exporter),
                "--scene-dir",
                str(dense_scene),
                "--output-dir",
                str(dense_sparse),
                "--model",
                args.model,
                "--confidence",
                "1.0",
                "--max-points",
                str(FALLBACK_MAX_POINTS),
                "--seed",
                str(SEED),
            ]
            try:
                run_command(
                    dense_command,
                    vggt_root,
                    log_path,
                    args.gpu,
                    extra_environment,
                    "dense_feedforward_fallback",
                )
            except subprocess.CalledProcessError as error:
                dense_attempt = {"status": "failed", "failure": f"exit_{error.returncode}"}
            else:
                if sparse_complete(dense_sparse):
                    try:
                        dense_stats = audit_sparse(dense_sparse, args.grid_size)
                        dense_reasons = dense_geometry_reasons(dense_stats, expected_images)
                    except (OSError, TypeError, ValueError, RuntimeError) as error:
                        dense_attempt = {
                            "status": "failed",
                            "failure": "invalid_sparse_output",
                            "detail": str(error),
                        }
                    else:
                        dense_attempt = {
                            "status": "rejected" if dense_reasons else "accepted",
                            "geometry": dense_stats,
                            "reasons": dense_reasons,
                        }
                        select_dense = not dense_reasons and selected_source is None
                        if not dense_reasons and dense_consensus_requested:
                            try:
                                dense_consensus_reasons, dense_consensus_diagnostics = (
                                    preba_dense_camera_consensus(
                                        preba,
                                        dense_sparse,
                                        preba_stats,
                                        dense_stats,
                                    )
                                )
                            except (OSError, TypeError, ValueError, RuntimeError) as error:
                                dense_consensus_reasons = ["invalid_camera_consensus"]
                                dense_consensus_diagnostics = {
                                    "detail": str(error),
                                    "passes": False,
                                }
                            dense_attempt["preBA_camera_consensus_reasons"] = (
                                dense_consensus_reasons
                            )
                            dense_attempt["preBA_camera_consensus_diagnostics"] = (
                                dense_consensus_diagnostics
                            )
                            select_dense = not dense_consensus_reasons
                        if select_dense:
                            selected = "dense_feedforward_fallback"
                            selected_protocol = "dense_feedforward_fallback"
                            selected_source = dense_sparse
                            dense_attempt["selected"] = True
                            dense_budget = workspace / "dense_query_budget.json"
                            dense_budget.write_text(
                                json.dumps(
                                    {
                                        "schema_version": 1,
                                        "protocol": "dense_feedforward_fallback",
                                        "official_vggt_commit": vggt_commit,
                                        "seed": SEED,
                                        "ground_truth_used": False,
                                        "external_focal_length_used": False,
                                        "preprocessing": "official_vggt_crop",
                                        "confidence_fraction": 1.0,
                                        "sampling_policy": "strict_uniform_cap",
                                        "camera_model": "PINHOLE",
                                        "per_frame_cameras": True,
                                        "single_view_points_allowed": True,
                                        "max_output_observations": FALLBACK_MAX_POINTS,
                                        "realized_images": dense_stats["registered_images"],
                                        "realized_cameras": dense_stats["camera_count"],
                                        "realized_observations": dense_stats["observations"],
                                        "realized_points3D": dense_stats["points3D"],
                                    },
                                    indent=2,
                                    allow_nan=False,
                                )
                                + "\n",
                                encoding="utf-8",
                            )
                            selected_query_source = dense_budget
                else:
                    dense_attempt = {"status": "failed", "failure": "incomplete_output"}

        if selected_source is None or selected_query_source is None or selected is None:
            raise RuntimeError(
                "VGGT primary and all scene-independent fallback candidates failed geometry validation"
            )

        executed_components = ["orchestrator", "primary_launcher", "shared_query_budget"]
        if fallback_attempts:
            executed_components.append("tracked_fallback_launcher")
        if dense_attempt is not None:
            executed_components.append("dense_exporter")

        report: dict[str, object] = {
            "schema_version": 1,
            "implementation_provenance": implementation_provenance,
            "executed_components": executed_components,
            "selected": selected,
            "selected_protocol": selected_protocol,
            "reason": (
                "primary_BA_pass"
                if selected_protocol == "primary_strict_tracked" and selected == "BA"
                else (
                    "ambiguous_BA+dense_preBA_camera_consensus"
                    if selected_protocol == "dense_feedforward_fallback"
                    and dense_consensus_requested
                    and not dense_consensus_reasons
                    else (
                        "primary_preBA_fallback:" + "+".join(primary_selection_reasons)
                        if selected_protocol == "primary_strict_tracked"
                        else "primary_weak:" + "+".join(primary_geometry_reasons)
                    )
                )
            ),
            "expected_images": expected_images,
            "preBA": preba_stats,
            "BA": ba_stats,
            "primary_status": "complete" if ba_stats is not None else primary_failure or "incomplete",
            "primary_selected_state": primary_selection,
            "primary_selection_reasons": primary_selection_reasons,
            "primary_geometry_reasons": primary_geometry_reasons,
            "primary_geometry_diagnostics": primary_geometry_diagnostics,
            "preBA_geometry_reasons": preba_geometry_reasons,
            "preBA_geometry_diagnostics": preba_geometry_diagnostics,
            "BA_geometry_reasons": ba_geometry_reasons,
            "BA_geometry_diagnostics": ba_geometry_diagnostics,
            "calibration_refinement_reasons": calibration_reasons,
            "calibration_refinement_diagnostics": calibration_diagnostics,
            "force_dense_fallback": force_dense_fallback,
            "dense_preBA_camera_consensus_requested": dense_consensus_requested,
            "dense_preBA_camera_consensus_reasons": dense_consensus_reasons,
            "dense_preBA_camera_consensus_diagnostics": dense_consensus_diagnostics,
            "point_retention": retention,
            "tracked_fallback_attempts": fallback_attempts,
            "dense_fallback_attempt": dense_attempt,
            "thresholds": {
                "all_images_registered": True,
                "median_2d_coverage_min": MIN_MEDIAN_COVERAGE,
                "point_retention_min": 0.10,
                "low_retention_boundary": 0.35,
                "low_retention_reprojection_max": 0.80,
                "active_view_fraction_min": MIN_ACTIVE_VIEW_FRACTION,
                "track_yield_boundary": MIN_TRACK_YIELD,
                "normalized_covisibility_lambda2_min_when_low_yield": (
                    MIN_NORMALIZED_COVISIBILITY
                ),
                "max_stable_ba_focal_drift_factor": (
                    MAX_STABLE_BA_FOCAL_DRIFT_FACTOR
                ),
                "max_stable_reprojection_with_large_focal_drift": (
                    MAX_STABLE_REPROJECTION_WITH_LARGE_FOCAL_DRIFT
                ),
                "max_preBA_dense_center_log_shape_p90": (
                    MAX_PREBA_DENSE_CENTER_LOG_SHAPE_P90
                ),
                "max_preBA_dense_center_log_shape_max": (
                    MAX_PREBA_DENSE_CENTER_LOG_SHAPE_MAX
                ),
                "max_preBA_dense_relative_rotation_p90_degrees": (
                    MAX_PREBA_DENSE_RELATIVE_ROTATION_P90_DEGREES
                ),
                "max_preBA_dense_relative_rotation_max_degrees": (
                    MAX_PREBA_DENSE_RELATIVE_ROTATION_MAX_DEGREES
                ),
                "max_preBA_dense_log_focal_p90": MAX_PREBA_DENSE_LOG_FOCAL_P90,
                "max_preBA_dense_log_focal_max": MAX_PREBA_DENSE_LOG_FOCAL_MAX,
                "min_preBA_dense_coverage_gain": MIN_PREBA_DENSE_COVERAGE_GAIN,
                "tracked_multi_view_point_fraction_min": 0.95,
                "tracked_camera_model": "shared SIMPLE_PINHOLE",
                "dense_camera_model": "per-frame PINHOLE",
                "fallback_anchor_hypotheses_max": FALLBACK_ANCHOR_HYPOTHESES,
                "coverage_grid": args.grid_size,
            },
            "vggt": {
                "official_commit": vggt_commit,
                "runtime": vggt_runtime,
                "seed": SEED,
                "same_tracking_run_for_preba_and_ba": True,
                "query_frame_policy": "all_frames_in_temporal_order",
                "query_frame_num": expected_images,
                "max_query_pts_per_frame": MAX_QUERY_POINTS,
                "query_budget_policy": "spatial_balanced",
                "tracker_max_frame_query_products": TRACKER_MAX_POINTS,
                "max_output_points": expected_images * MAX_QUERY_POINTS,
                "supplemental_queries": False,
                "external_focal_length_used": False,
                "weight_provenance": weight_provenance,
                "fallback": {
                    "trigger_uses_ground_truth": False,
                    "cyclic_anchor_indexes": fallback_anchor_indexes(expected_images),
                    "max_query_pts_per_frame": FALLBACK_MAX_QUERY_POINTS,
                    "query_budget_policy": "random_combined_detector_pool",
                    "query_sampling": "seeded_random",
                    "query_frame_order_policy": "cyclic_temporal",
                    "tracker_max_frame_query_products": TRACKER_MAX_POINTS,
                    "max_output_points": FALLBACK_MAX_POINTS,
                    "dense_preprocess": "crop",
                    "dense_confidence_fraction": 1.0,
                    "dense_sampler": "strict_uniform_cap",
                    "dense_single_view_points_allowed": True,
                },
            },
            "query_budget_validation": (
                primary_budget_validation["checks"]
                if primary_budget_validation is not None
                else None
            ),
            "input_preparation": input_preparation,
        }

        if capture_implementation_provenance(launcher, fallback_launcher, dense_exporter) != (
            implementation_provenance
        ):
            raise RuntimeError("Initialization implementation changed while the run was active")
        publish_initialization(data, selected_source, selected_query_source, report, log_path)
        return report


def run_locked(args: argparse.Namespace, data: Path) -> None:
    """Validate, initialize, and publish while the scene directory is locked."""

    for attribute, expected_kind in (("tracker_model", "file"),):
        value = getattr(args, attribute)
        if value is None:
            continue
        resolved = value.expanduser().resolve(strict=True)
        if expected_kind == "file" and not resolved.is_file():
            raise ValueError(f"--{attribute.replace('_', '-')} must name a file: {resolved}")
        if expected_kind == "directory" and not resolved.is_dir():
            raise ValueError(f"--{attribute.replace('_', '-')} must name a directory: {resolved}")
        setattr(args, attribute, resolved)
    model_path = Path(args.model).expanduser()
    if model_path.exists():
        args.model = str(model_path.resolve())
    vggt_root = args.vggt_root.resolve()
    vggt_commit = validate_vggt_checkout(vggt_root)
    vggt_runtime = validate_vggt_runtime(args.python, vggt_root)
    launcher = Path(__file__).resolve().with_name("run_vggt_ba.py")
    fallback_launcher = Path(__file__).resolve().with_name("run_vggt_fallback_ba.py")
    dense_exporter = Path(__file__).resolve().with_name("export_vggt_feedforward.py")
    required_scripts = (launcher, fallback_launcher, dense_exporter)
    missing_scripts = [path for path in required_scripts if not path.is_file()]
    if missing_scripts:
        raise FileNotFoundError(f"VGGT initialization scripts not found: {missing_scripts}")
    scene = data / "vggt"
    images = scene / "images"
    if not images.is_dir():
        raise FileNotFoundError(f"Prepared VGGT images not found: {images}")
    image_entries = sorted(images.iterdir())
    invalid_entries = [
        path.name
        for path in image_entries
        if not path.is_file() or path.suffix.lower() != PREPARED_IMAGE_SUFFIX
    ]
    if invalid_entries:
        raise ValueError(f"VGGT image directory contains non-canonical entries: {invalid_entries}")
    image_paths = image_entries
    expected_images = len(image_paths)
    if expected_images == 0:
        raise ValueError(f"No VGGT input images found in {images}")
    expected_names = [f"{index:03d}.png" for index in range(expected_images)]
    actual_names = [path.name for path in image_paths]
    if actual_names != expected_names:
        raise ValueError(f"VGGT proxy images must follow temporal names {expected_names}")
    input_preparation = preparation_record(data, expected_images, args.expected_proxy_mode)

    publication = publication_paths(data)
    outputs = tuple(target for target, _, _ in publication)
    transaction_paths = tuple(
        path for _, staged, backup in publication for path in (staged, backup)
    ) + publication_state_paths(data) + (
        scene / ".query_budget.json.tmp",
        data / ".vggt_selector.json.tmp",
    )
    if args.overwrite:
        restore_stale_publication(data)
        for path in transaction_paths:
            remove_path(path)
    else:
        existing = [
            path
            for path in (*outputs, *transaction_paths)
            if path.exists() or path.is_symlink()
        ]
        if existing:
            raise FileExistsError(f"VGGT outputs already exist; pass --overwrite: {existing}")

    report = run_initialization(
        args,
        data,
        vggt_root,
        launcher,
        fallback_launcher,
        dense_exporter,
        images,
        expected_images,
        vggt_commit,
        vggt_runtime,
        input_preparation,
    )
    print(json.dumps(report, indent=2, allow_nan=False))


def main() -> None:
    args = parse_args()
    data = args.data.resolve()
    if not data.is_dir():
        raise FileNotFoundError(f"Prepared GS2CI scene directory not found: {data}")
    lock_fd = os.open(data, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another VGGT initialization is running for {data}") from error
        run_locked(args, data)
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)


if __name__ == "__main__":
    main()
