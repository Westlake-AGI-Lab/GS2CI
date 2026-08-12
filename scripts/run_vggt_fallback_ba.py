#!/usr/bin/env python3
# Portions adapted from VGGT, Copyright (c) Meta Platforms, Inc. and affiliates.
# VGGT license terms: LICENSES/VGGT.txt; see THIRD_PARTY_NOTICES.
"""Run the deterministic tracked-BA fallback on an official VGGT checkout.

The fallback keeps the prepared proxy filenames unchanged and only rotates the
order in which official VGGT reads them.  The caller supplies the cyclic anchor;
no scene identity, ground truth camera, or external focal length is consulted.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pycolmap
import torch

import demo_colmap
from vggt.dependency import track_predict


EXPECTED_VGGT_COMMIT = "44b3afbd1869d8bde4894dd8ea1e293112dd5eba"
SEED = 42
MAX_QUERY_POINTS = 4096
TRACKER_MAX_POINTS = 32768
MAX_OUTPUT_POINTS = 15000
KEYPOINT_EXTRACTOR = "aliked+sp"
CAMERA_TYPE = "SIMPLE_PINHOLE"
MAX_REPROJECTION_ERROR = 8.0
VISIBILITY_THRESHOLD = 0.2
CONFIDENCE_THRESHOLD = 5.0

_query_stats: list[dict[str, Any]] = []
_query_report: dict[str, Any] | None = None


def parse_args() -> argparse.Namespace:
    """Parse the frozen fallback protocol without modifying official VGGT."""

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--scene_dir", type=Path, required=True, help="Directory containing images/")
    parser.add_argument(
        "--anchor-index",
        "--anchor_index",
        dest="anchor_index",
        type=int,
        required=True,
        help="Canonical frame index to load first; the remaining frames follow cyclically",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--use_ba", action="store_true", default=False)
    parser.add_argument("--shared_camera", action="store_true", default=False)
    parser.add_argument("--camera_type", default=CAMERA_TYPE)
    parser.add_argument("--max_reproj_error", type=float, default=8.0)
    parser.add_argument("--vis_thresh", type=float, default=0.2)
    parser.add_argument(
        "--query_frame_num",
        type=int,
        help="Must equal the number of prepared frames; omitted means all frames",
    )
    parser.add_argument("--max_query_pts", type=int, default=MAX_QUERY_POINTS)
    parser.add_argument("--tracker_max_points", type=int, default=TRACKER_MAX_POINTS)
    parser.add_argument("--max_points", type=int, default=MAX_OUTPUT_POINTS)
    parser.add_argument("--fine_tracking", action="store_true", default=True)
    parser.add_argument("--conf_thres_value", type=float, default=5.0)
    return parser.parse_args()


def canonical_images(scene_dir: Path) -> list[Path]:
    """Return and validate the prepared temporal image sequence."""

    image_dir = scene_dir / "images"
    if not image_dir.is_dir():
        raise FileNotFoundError(f"VGGT images directory not found: {image_dir}")
    image_paths = sorted(image_dir.iterdir())
    if not image_paths:
        raise ValueError(f"No VGGT input images found in {image_dir}")
    expected_names = [f"{index:03d}.png" for index in range(len(image_paths))]
    actual_names = [path.name for path in image_paths]
    if any(not path.is_file() for path in image_paths) or actual_names != expected_names:
        raise ValueError(f"VGGT proxy images must follow temporal names {expected_names}")
    return image_paths


def cyclic_order(paths: list[Path], anchor_index: int) -> list[Path]:
    """Rotate a canonical list without changing any filename."""

    if isinstance(anchor_index, bool) or not isinstance(anchor_index, int):
        raise TypeError("anchor_index must be an integer")
    if not 0 <= anchor_index < len(paths):
        raise ValueError(f"anchor_index must be in [0, {len(paths) - 1}], got {anchor_index}")
    return paths[anchor_index:] + paths[:anchor_index]


def validate_protocol_args(args: argparse.Namespace, frame_count: int) -> None:
    """Reject command-line drift from the documented fallback protocol."""

    query_frame_num = frame_count if args.query_frame_num is None else args.query_frame_num
    required = {
        "seed": (args.seed, SEED),
        "query_frame_num": (query_frame_num, frame_count),
        "max_query_pts": (args.max_query_pts, MAX_QUERY_POINTS),
        "tracker_max_points": (args.tracker_max_points, TRACKER_MAX_POINTS),
        "max_points": (args.max_points, MAX_OUTPUT_POINTS),
        "camera_type": (args.camera_type, CAMERA_TYPE),
        "max_reproj_error": (args.max_reproj_error, MAX_REPROJECTION_ERROR),
        "vis_thresh": (args.vis_thresh, VISIBILITY_THRESHOLD),
        "conf_thres_value": (args.conf_thres_value, CONFIDENCE_THRESHOLD),
    }
    drifted = [name for name, (actual, expected) in required.items() if actual != expected]
    if drifted:
        details = ", ".join(
            f"{name}={required[name][0]!r} (required {required[name][1]!r})" for name in drifted
        )
        raise ValueError(f"Fallback protocol drifted: {details}")
    if not args.use_ba or not args.shared_camera or not args.fine_tracking:
        raise ValueError("Fallback requires tracked BA, a shared camera, and fine tracking")
    args.query_frame_num = frame_count


def validate_official_checkout() -> str:
    """Verify the actual imported demo belongs to the pinned official commit."""

    root = Path(demo_colmap.__file__).resolve().parent
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if head != EXPECTED_VGGT_COMMIT:
        raise ValueError(f"VGGT must be at {EXPECTED_VGGT_COMMIT}; found {head}")
    dirty = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if dirty:
        raise ValueError("VGGT checkout has modifications or untracked files")
    return head


def validate_official_api() -> None:
    """Fail clearly if the official VGGT tracking API is incompatible."""

    required = {
        "images",
        "conf",
        "points_3d",
        "masks",
        "max_query_pts",
        "query_frame_num",
        "keypoint_extractor",
        "max_points_num",
        "fine_tracking",
        "complete_non_vis",
    }
    parameters = set(inspect.signature(track_predict.predict_tracks).parameters)
    missing = sorted(required - parameters)
    if missing:
        raise RuntimeError(f"Unsupported official VGGT predict_tracks API; missing {missing}")


def install_weight_loader() -> None:
    """Use the same optional local-weight variables as the strict launcher."""

    model_source = os.environ.get("GS2CI_VGGT_MODEL")
    tracker_source = os.environ.get("GS2CI_VGGSFM_TRACKER")
    if not model_source and not tracker_source:
        return
    original_loader = torch.hub.load_state_dict_from_url

    def load_state_dict(url: str, *args: Any, **kwargs: Any) -> Any:
        if model_source and "VGGT-1B" in url:
            model_path = Path(model_source).expanduser()
            if model_path.is_file():
                return torch.load(model_path, map_location="cpu")
            return demo_colmap.VGGT.from_pretrained(model_source).state_dict()
        if tracker_source and "vggsfm_v2_tracker.pt" in url:
            return torch.load(Path(tracker_source).expanduser(), map_location="cpu")
        return original_loader(url, *args, **kwargs)

    torch.hub.load_state_dict_from_url = load_state_dict


def install_cyclic_image_order(rotated_paths: list[Path]) -> None:
    """Override only VGGT's image glob, retaining the canonical basenames."""

    original_glob = demo_colmap.glob.glob
    canonical_order = [str(path) for path in rotated_paths]
    resolved_order = [str(path.resolve()) for path in rotated_paths]
    target_image_dir = rotated_paths[0].parent.resolve()

    def cyclic_image_glob(pattern: str, *args: Any, **kwargs: Any) -> list[str]:
        paths = original_glob(pattern, *args, **kwargs)
        if Path(pattern).expanduser().parent.resolve() == target_image_dir:
            discovered = {str(Path(path).resolve()) for path in paths}
            expected = set(resolved_order)
            if len(paths) != len(canonical_order) or discovered != expected:
                missing = sorted(expected - discovered)
                extra = sorted(discovered - expected)
                raise RuntimeError(
                    "VGGT image glob changed during launch; "
                    f"count={len(paths)}, expected_count={len(canonical_order)}, "
                    f"missing={missing}, extra={extra}"
                )
            return list(canonical_order)
        return paths

    demo_colmap.glob.glob = cyclic_image_glob


def install_temporal_query_order() -> None:
    """Keep all-frame fallback queries in the cyclic temporal load order."""

    def temporal_rank(
        images: torch.Tensor, query_frame_num: int, **_kwargs: Any
    ) -> list[int]:
        frame_count = int(images.shape[0])
        if query_frame_num != frame_count:
            raise ValueError(
                "Temporal fallback ranking requires every prepared frame; "
                f"requested {query_frame_num} of {frame_count}"
            )
        return list(range(frame_count))

    track_predict.generate_rank_by_dino = temporal_rank


def fallback_forward_on_query(
    query_index: int,
    images: torch.Tensor,
    conf: Any,
    points_3d: Any,
    fmaps_for_tracker: torch.Tensor,
    keypoint_extractors: dict[str, Any],
    tracker: Any,
    max_points_num: int,
    fine_tracking: bool,
    device: torch.device,
) -> tuple[Any, Any, Any, Any, Any]:
    """Run one official tracker query with the historical global random cap."""

    frame_num, _, height, width = images.shape
    query_points = track_predict.extract_keypoints(
        images[query_index], keypoint_extractors, round_keypoints=False
    )
    raw_count = int(query_points.shape[1])
    selected_indices = torch.randperm(raw_count, device=device)[: min(raw_count, MAX_QUERY_POINTS)]
    query_points = query_points[:, selected_indices]
    query_stat: dict[str, Any] = {
        "frame_index": int(query_index),
        "keypoint_extractors": list(keypoint_extractors),
        "raw_combined_query_points": raw_count,
        "selected_query_points": int(query_points.shape[1]),
        "max_query_points": MAX_QUERY_POINTS,
        "query_budget_policy": "random",
        "ground_truth_used": False,
    }

    query_points_long = query_points.squeeze(0).round().long()
    pred_color = images[query_index][:, query_points_long[:, 1], query_points_long[:, 0]]
    pred_color = (pred_color.permute(1, 0).cpu().numpy() * 255).astype(np.uint8)

    if conf is not None and points_3d is not None:
        if height != width or conf.shape[-2] != conf.shape[-1] or conf.shape[:3] != points_3d.shape[:3]:
            raise ValueError("Official VGGT tracking expects aligned square confidence and point maps")
        scale = conf.shape[-1] / width
        query_points_scaled = (query_points.squeeze(0) * scale).round().long().cpu().numpy()
        pred_conf = conf[query_index][query_points_scaled[:, 1], query_points_scaled[:, 0]]
        pred_point_3d = points_3d[query_index][query_points_scaled[:, 1], query_points_scaled[:, 0]]
        valid_mask = pred_conf > 1.2
        if valid_mask.sum() > 512:
            query_points = query_points[:, valid_mask]
            pred_conf = pred_conf[valid_mask]
            pred_point_3d = pred_point_3d[valid_mask]
            pred_color = pred_color[valid_mask]
    else:
        pred_conf = None
        pred_point_3d = None
    query_stat["selected_after_confidence_filter"] = int(query_points.shape[1])
    _query_stats.append(query_stat)

    reorder_index = track_predict.calculate_index_mappings(query_index, frame_num, device=device)
    images_feed, fmaps_feed = track_predict.switch_tensor_order(
        [images, fmaps_for_tracker], reorder_index, dim=0
    )
    images_feed = images_feed[None]
    fmaps_feed = fmaps_feed[None]
    all_points_num = int(images_feed.shape[1] * query_points.shape[1])
    if all_points_num > max_points_num:
        split_count = (all_points_num + max_points_num - 1) // max_points_num
        query_point_chunks = torch.chunk(query_points, split_count, dim=1)
    else:
        query_point_chunks = [query_points]

    pred_track, pred_vis, _ = track_predict.predict_tracks_in_chunks(
        tracker,
        images_feed,
        query_point_chunks,
        fmaps_feed,
        fine_tracking=fine_tracking,
    )
    pred_track, pred_vis = track_predict.switch_tensor_order(
        [pred_track, pred_vis], reorder_index, dim=1
    )
    return (
        pred_track.squeeze(0).float().cpu().numpy(),
        pred_vis.squeeze(0).float().cpu().numpy(),
        pred_conf,
        pred_point_3d,
        pred_color,
    )


def fallback_predict_tracks(
    original_predict_tracks: Any,
    images: torch.Tensor,
    *args: Any,
    **kwargs: Any,
) -> tuple[Any, Any, Any, Any, Any]:
    """Run official tracking, retain supplemental queries, and cap BA input."""

    global _query_report
    _query_stats.clear()
    frame_count = int(images.shape[0])
    kwargs.update(
        {
            "max_query_pts": MAX_QUERY_POINTS,
            "query_frame_num": frame_count,
            "keypoint_extractor": KEYPOINT_EXTRACTOR,
            "max_points_num": TRACKER_MAX_POINTS,
            "fine_tracking": True,
            "complete_non_vis": True,
        }
    )
    outputs = original_predict_tracks(images, *args, **kwargs)
    if len(outputs) != 5:
        raise RuntimeError("Unsupported official VGGT predict_tracks return signature")
    pred_tracks, pred_vis, pred_confs, pred_points_3d, pred_colors = outputs
    if pred_points_3d is None:
        raise RuntimeError("Official VGGT tracking did not return 3D query points")

    initial_indexes = list(range(frame_count))
    initial_count = len(initial_indexes)
    if len(_query_stats) < initial_count:
        raise RuntimeError("VGGT query audit is shorter than its initial query-frame list")
    initial_queries = [dict(stat, phase="initial") for stat in _query_stats[:initial_count]]
    supplemental_queries = [
        dict(stat, phase="supplemental") for stat in _query_stats[initial_count:]
    ]
    actual_initial_indexes = [int(stat["frame_index"]) for stat in initial_queries]
    if actual_initial_indexes != initial_indexes:
        raise RuntimeError(
            f"Official VGGT query order drifted: {actual_initial_indexes} != {initial_indexes}"
        )

    tracks_before_cap = int(pred_points_3d.shape[0])
    if tracks_before_cap > MAX_OUTPUT_POINTS:
        selected = np.random.choice(tracks_before_cap, MAX_OUTPUT_POINTS, replace=False)
        selected.sort()
        pred_tracks = pred_tracks[:, selected]
        pred_vis = pred_vis[:, selected]
        pred_points_3d = pred_points_3d[selected]
        pred_colors = pred_colors[selected]
        if pred_confs is not None:
            pred_confs = pred_confs[selected]
    tracks_after_cap = int(pred_points_3d.shape[0])
    if tracks_after_cap > MAX_OUTPUT_POINTS:
        raise AssertionError(f"Fallback output cap failed: {tracks_after_cap} > {MAX_OUTPUT_POINTS}")

    _query_report = {
        "schema_version": 1,
        "protocol": "tracked_ba_cyclic_anchor_fallback",
        "official_vggt_commit": EXPECTED_VGGT_COMMIT,
        "ground_truth_used": False,
        "external_camera_or_focal_input_used": False,
        "seed": SEED,
        "num_frames": frame_count,
        "requested_query_frame_num": frame_count,
        "initial_query_frame_indexes": initial_indexes,
        "query_frame_order_policy": "cyclic_temporal",
        "max_query_points_per_frame": MAX_QUERY_POINTS,
        "query_budget_policy": "random_combined_detector_pool",
        "initial_keypoint_extractor": KEYPOINT_EXTRACTOR,
        "supplemental_policy": "official_complete_non_vis",
        "tracker_max_frame_query_products": TRACKER_MAX_POINTS,
        "fine_tracking": True,
        "supplemental_queries_enabled": True,
        "initial_queries": initial_queries,
        "supplemental_queries": supplemental_queries,
        "supplemental_query_count": len(supplemental_queries),
        "initial_selected_query_points_total": sum(
            int(stat["selected_query_points"]) for stat in initial_queries
        ),
        "max_output_points": MAX_OUTPUT_POINTS,
        "tracks_before_output_cap": tracks_before_cap,
        "tracks_after_output_cap": tracks_after_cap,
    }
    return pred_tracks, pred_vis, pred_confs, pred_points_3d, pred_colors


def validate_sparse_output(path: Path, canonical_names: list[str]) -> dict[str, int]:
    """Verify that the BA output retained every canonical filename."""

    required = ("cameras.bin", "images.bin", "points3D.bin")
    missing = [name for name in required if not (path / name).is_file()]
    if missing:
        raise RuntimeError(f"Fallback BA sparse output is incomplete; missing {missing}")
    reconstruction = pycolmap.Reconstruction(str(path))
    output_names = sorted(image.name for image in reconstruction.images.values())
    if output_names != canonical_names:
        raise RuntimeError(f"Fallback changed canonical image names: {output_names} != {canonical_names}")
    registered_images = sum(bool(image.registered) for image in reconstruction.images.values())
    if registered_images != len(canonical_names):
        raise RuntimeError("Fallback BA did not register every canonical image")
    if len(reconstruction.cameras) != 1:
        raise RuntimeError("Fallback BA did not retain one shared camera")
    camera_models = {camera.model.name for camera in reconstruction.cameras.values()}
    if camera_models != {CAMERA_TYPE}:
        raise RuntimeError(f"Fallback BA camera model drifted: {sorted(camera_models)}")
    return {
        "registered_images": registered_images,
        "camera_count": len(reconstruction.cameras),
        "points3D": len(reconstruction.points3D),
    }


def main() -> None:
    args = parse_args()
    scene_dir = args.scene_dir.expanduser().resolve(strict=True)
    image_paths = canonical_images(scene_dir)
    validate_protocol_args(args, len(image_paths))
    official_commit = validate_official_checkout()
    validate_official_api()
    rotated_paths = cyclic_order(image_paths, args.anchor_index)

    sparse_dir = scene_dir / "sparse"
    report_path = scene_dir / "query_budget.json"
    for output in (sparse_dir, report_path):
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Refusing to overwrite fallback output: {output}")

    install_weight_loader()
    install_cyclic_image_order(rotated_paths)
    install_temporal_query_order()
    original_predict_tracks = track_predict.predict_tracks
    track_predict._forward_on_query = fallback_forward_on_query
    demo_colmap.predict_tracks = lambda images, *positional, **keyword: fallback_predict_tracks(
        original_predict_tracks, images, *positional, **keyword
    )

    with torch.no_grad():
        succeeded = demo_colmap.demo_fn(args)
    if succeeded is not True or _query_report is None:
        raise RuntimeError("Official VGGT did not complete the fallback tracked-BA run")

    canonical_names = [path.name for path in image_paths]
    sparse_stats = validate_sparse_output(sparse_dir, canonical_names)
    report = dict(_query_report)
    report.update(
        {
            "official_vggt_commit": official_commit,
            "anchor_index": args.anchor_index,
            "canonical_image_order": canonical_names,
            "vggt_load_order": [path.name for path in rotated_paths],
            "shared_camera": True,
            "camera_type": CAMERA_TYPE,
            "bundle_adjustment": True,
            "sparse": sparse_stats,
        }
    )
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
