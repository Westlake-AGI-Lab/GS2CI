#!/usr/bin/env python3
# Portions adapted from VGGT, Copyright (c) Meta Platforms, Inc. and affiliates.
# VGGT license terms: LICENSES/VGGT.txt; see THIRD_PARTY_NOTICES.
"""Run the paper's strict all-frame tracking protocol on an official VGGT checkout."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pycolmap
import torch

import demo_colmap
from vggt.dependency import track_predict

from vggt_query_budget import apply_global_query_budget


MAX_QUERY_POINTS = 2560
TRACKER_MAX_POINTS = 32768
QUERY_POLICY = "spatial_balanced"

_query_stats: list[dict[str, Any]] = []
_query_report: dict[str, Any] | None = None


def uniform_temporal_query_frames(images: Any, query_frame_num: int, **_: Any) -> list[int]:
    """Select the requested frames uniformly in temporal order, without content ranking."""

    frame_count = int(images.shape[0])
    target_count = min(int(query_frame_num), frame_count)
    if target_count <= 0:
        raise ValueError("query_frame_num and frame count must be positive")
    indexes = np.rint(np.linspace(0, frame_count - 1, target_count, dtype=np.float64)).astype(np.int64)
    result = [int(value) for value in indexes]
    if len(result) != target_count or len(set(result)) != target_count or result[0] != 0:
        raise RuntimeError(f"Invalid uniform temporal query frames: {result}")
    return result


def extract_keypoints_with_metadata(
    query_image: torch.Tensor,
    extractors: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Collect detector points and provenance in the same order as official VGGT."""

    point_sets = []
    detector_ids = []
    detector_scores = []
    detector_names = []
    with torch.no_grad():
        for detector_index, (extractor_name, extractor) in enumerate(extractors.items()):
            extracted = extractor.extract(query_image, invalid_mask=None)
            points = extracted["keypoints"]
            point_count = int(points.shape[1])
            point_sets.append(points)
            detector_names.append(extractor_name)
            detector_ids.append(
                torch.full((1, point_count), detector_index, dtype=torch.long, device=points.device)
            )
            scores = extracted.get("keypoint_scores")
            if scores is None:
                scores = points.new_full((1, point_count), float("nan"))
            else:
                scores = scores.reshape(1, point_count).to(device=points.device, dtype=points.dtype)
            detector_scores.append(scores)
    if not point_sets:
        raise RuntimeError("VGGT did not initialize a keypoint extractor")
    return torch.cat(point_sets, dim=1), {
        "detector_names": detector_names,
        "detector_ids": torch.cat(detector_ids, dim=1),
        "detector_scores": torch.cat(detector_scores, dim=1),
    }


def strict_forward_on_query(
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
    """Run one official tracker query after applying the frozen global point budget."""

    frame_num, _, height, width = images.shape
    query_points, metadata = extract_keypoints_with_metadata(images[query_index], keypoint_extractors)
    query_points, query_budget = apply_global_query_budget(
        query_points,
        MAX_QUERY_POINTS,
        policy=QUERY_POLICY,
        metadata=metadata,
        image_size=(height, width),
    )
    query_budget.update({"frame_index": int(query_index), "phase": "initial"})
    _query_stats.append(query_budget)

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
    query_budget["selected_after_confidence_filter"] = int(query_points.shape[1])

    reorder_index = track_predict.calculate_index_mappings(query_index, frame_num, device=device)
    images_feed, fmaps_feed = track_predict.switch_tensor_order(
        [images, fmaps_for_tracker], reorder_index, dim=0
    )
    images_feed = images_feed[None]
    fmaps_feed = fmaps_feed[None]
    all_points_num = images_feed.shape[1] * query_points.shape[1]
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


def strict_predict_tracks(original_predict_tracks: Any, images: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
    """Call official tracking with the exact all-frame paper protocol and retain its audit."""

    global _query_report
    _query_stats.clear()
    frame_count = int(images.shape[0])
    kwargs.update(
        {
            "query_frame_num": frame_count,
            "max_query_pts": MAX_QUERY_POINTS,
            "max_points_num": TRACKER_MAX_POINTS,
            "complete_non_vis": False,
        }
    )
    outputs = original_predict_tracks(images, *args, **kwargs)
    if len(outputs) != 5:
        raise RuntimeError("Unsupported VGGT predict_tracks return signature")
    expected_indexes = list(range(frame_count))
    actual_indexes = [int(stat["frame_index"]) for stat in _query_stats]
    selected_counts = [int(stat["selected_query_points"]) for stat in _query_stats]
    if actual_indexes != expected_indexes:
        raise RuntimeError(f"VGGT query order drifted: {actual_indexes} != {expected_indexes}")
    if selected_counts != [MAX_QUERY_POINTS] * frame_count:
        raise RuntimeError(f"VGGT query budget was not fully realized: {selected_counts}")

    track_count = int(outputs[3].shape[0])
    output_limit = frame_count * MAX_QUERY_POINTS
    if track_count > output_limit:
        raise RuntimeError(f"VGGT tracker exceeded the frozen output limit: {track_count} > {output_limit}")
    _query_report = {
        "schema_version": 1,
        "strict_query_budget": True,
        "query_budget_policy": QUERY_POLICY,
        "ground_truth_used": False,
        "num_frames": frame_count,
        "requested_query_frame_num": frame_count,
        "expected_initial_query_frames": frame_count,
        "initial_query_frame_indexes": actual_indexes,
        "max_query_points_per_frame": MAX_QUERY_POINTS,
        "tracker_max_frame_query_products": TRACKER_MAX_POINTS,
        "initial_queries": list(_query_stats),
        "initial_selected_query_points_total": sum(selected_counts),
        "initial_selected_query_points_limit": output_limit,
        "supplemental_queries_enabled": False,
        "supplemental_queries": [],
        "supplemental_query_count": 0,
        "max_output_points": output_limit,
        "tracks_before_output_cap": track_count,
        "tracks_after_output_cap": track_count,
    }
    return outputs


def install_weight_loader() -> None:
    """Allow optional local weights while preserving official URL loading by default."""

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


def install_geometry_capture(scene_dir: Path) -> dict[str, Any]:
    """Capture the reconstruction immediately before native BA and export both states."""

    state: dict[str, Any] = {}
    original_bundle_adjustment = pycolmap.bundle_adjustment
    original_rename = demo_colmap.rename_colmap_recons_and_rescale_camera

    def capture_bundle_adjustment(reconstruction: Any, options: Any) -> Any:
        state["preba"] = copy.deepcopy(reconstruction)
        return original_bundle_adjustment(reconstruction, options)

    def rename_and_export(reconstruction: Any, *args: Any, **kwargs: Any) -> Any:
        renamed = original_rename(reconstruction, *args, **kwargs)
        if "preba" not in state:
            raise RuntimeError("VGGT bundle adjustment did not expose a PreBA reconstruction")
        preba = original_rename(state.pop("preba"), *args, **kwargs)
        preba_dir = scene_dir / "sparse_preba"
        preba_dir.mkdir()
        preba.write(str(preba_dir))
        if hasattr(preba, "write_text"):
            preba.write_text(str(preba_dir))
        state["preba_named"] = preba
        state["ba_named"] = renamed
        return renamed

    pycolmap.bundle_adjustment = capture_bundle_adjustment
    demo_colmap.rename_colmap_recons_and_rescale_camera = rename_and_export
    return state


def install_sorted_image_order(image_dir: Path) -> None:
    """Make official VGGT consume prepared proxy frames in deterministic temporal order."""

    original_glob = demo_colmap.glob.glob
    target_image_dir = image_dir.resolve()

    def sorted_image_glob(pattern: str, *args: Any, **kwargs: Any) -> list[str]:
        paths = original_glob(pattern, *args, **kwargs)
        if Path(pattern).expanduser().parent.resolve() == target_image_dir:
            return sorted(paths)
        return paths

    demo_colmap.glob.glob = sorted_image_glob


def main() -> None:
    args = demo_colmap.parse_args()
    if not args.use_ba or not args.shared_camera:
        raise ValueError("The GS2CI VGGT launcher requires --use_ba and --shared_camera")
    if args.seed != 42 or args.max_query_pts != MAX_QUERY_POINTS:
        raise ValueError("The frozen VGGT protocol requires seed 42 and 2560 query points per frame")
    scene_dir = Path(args.scene_dir).expanduser().resolve(strict=True)
    image_dir = scene_dir / "images"
    image_paths = sorted(image_dir.iterdir())
    if args.query_frame_num != len(image_paths) or not image_paths:
        raise ValueError("The frozen VGGT protocol must query every prepared image")
    expected_names = [f"{index:03d}.png" for index in range(len(image_paths))]
    if any(not path.is_file() for path in image_paths) or [path.name for path in image_paths] != expected_names:
        raise ValueError(f"VGGT proxy images must follow temporal names {expected_names}")
    for output in (scene_dir / "sparse", scene_dir / "sparse_preba", scene_dir / "query_budget.json"):
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Refusing to overwrite VGGT output: {output}")

    install_weight_loader()
    install_sorted_image_order(image_dir)
    state = install_geometry_capture(scene_dir)
    original_predict_tracks = track_predict.predict_tracks
    track_predict.generate_rank_by_dino = uniform_temporal_query_frames
    track_predict._forward_on_query = strict_forward_on_query
    demo_colmap.predict_tracks = lambda images, *positional, **keyword: strict_predict_tracks(
        original_predict_tracks, images, *positional, **keyword
    )

    with torch.no_grad():
        succeeded = demo_colmap.demo_fn(args)
    if succeeded is not True or _query_report is None:
        raise RuntimeError("Official VGGT did not complete the strict tracking run")
    ba_dir = scene_dir / "sparse"
    if "ba_named" not in state or not ba_dir.is_dir() or not (scene_dir / "sparse_preba").is_dir():
        raise RuntimeError("VGGT did not export both same-run PreBA and BA reconstructions")
    if hasattr(state["ba_named"], "write_text"):
        state["ba_named"].write_text(str(ba_dir))
    (scene_dir / "query_budget.json").write_text(
        json.dumps(_query_report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
