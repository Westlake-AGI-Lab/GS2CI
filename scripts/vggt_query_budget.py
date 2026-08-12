"""Small, device-agnostic helpers for enforcing tracker query budgets."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

import torch


def apply_global_query_budget(
    query_points: torch.Tensor,
    max_query_pts: int,
    *,
    policy: str = "random",
    metadata: dict[str, Any] | None = None,
    image_size: tuple[int, int] | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Keep at most ``max_query_pts`` from a combined detector pool.

    ``query_points`` is the concatenated output of every enabled detector and
    therefore has shape ``[1, N, 2]``.  ``policy="random"`` deliberately keeps
    the historical seeded ``torch.randperm`` behavior unchanged.

    ``policy="spatial_balanced"`` is deterministic and ground-truth-free.  It
    round-robins over a 2D grid, alternates detector provenance where possible,
    and prioritizes candidates farther from their grid-cell center.  Rounded
    pixel coordinates are emitted at most once, preventing ALIKED/SuperPoint
    duplicates from reappearing after the caller rounds locations for lookup.
    """

    if query_points.ndim != 3 or query_points.shape[0] != 1 or query_points.shape[2] != 2:
        raise ValueError(
            "query_points must have shape [1, N, 2], got "
            f"{tuple(query_points.shape)}"
        )
    if isinstance(max_query_pts, bool) or not isinstance(max_query_pts, int):
        raise TypeError("max_query_pts must be an integer")
    if max_query_pts <= 0:
        raise ValueError("max_query_pts must be positive")
    if policy not in {"random", "spatial_balanced"}:
        raise ValueError(
            "policy must be 'random' or 'spatial_balanced', got " f"{policy!r}"
        )

    raw_count = int(query_points.shape[1])
    detector_ids, detector_names, detector_scores = _normalize_metadata(
        metadata, raw_count, query_points.device
    )

    if policy == "random":
        # Do not special-case raw_count <= max_query_pts: historically this
        # branch permuted even an uncapped pool, and reproducibility depends on
        # preserving both the selected order and RNG consumption.
        selected_indices = torch.randperm(raw_count, device=query_points.device)[
            : min(raw_count, max_query_pts)
        ]
        policy_stats: dict[str, Any] = {
            "rounded_duplicate_candidates": None,
            "spatial_grid_rows": None,
            "spatial_grid_columns": None,
            "raw_occupied_grid_cells": None,
            "selected_occupied_grid_cells": None,
        }
    else:
        selected_indices, policy_stats = _spatial_balanced_indices(
            query_points,
            max_query_pts,
            detector_ids,
            detector_scores,
            image_size=image_size,
        )

    selected = query_points[:, selected_indices]
    if int(selected.shape[1]) > max_query_pts:
        raise AssertionError(
            f"global query cap failed: {selected.shape[1]} > {max_query_pts}"
        )

    raw_detector_counts = _detector_counts(detector_ids, detector_names)
    selected_detector_counts = _detector_counts(
        detector_ids.index_select(0, selected_indices), detector_names
    )
    stats: dict[str, Any] = {
        "raw_combined_query_points": raw_count,
        "selected_query_points": int(selected.shape[1]),
        "max_query_points": max_query_pts,
        "query_budget_policy": policy,
        "ground_truth_used": False,
        "raw_detector_counts": raw_detector_counts,
        "selected_detector_counts": selected_detector_counts,
    }
    stats.update(policy_stats)
    return selected, stats


def _normalize_metadata(
    metadata: dict[str, Any] | None,
    raw_count: int,
    device: torch.device,
) -> tuple[torch.Tensor, list[str], torch.Tensor]:
    """Validate optional extractor provenance without changing the public API."""

    if metadata is None:
        return (
            torch.zeros(raw_count, dtype=torch.long, device=device),
            ["combined"],
            torch.full((raw_count,), float("nan"), dtype=torch.float32, device=device),
        )
    if not isinstance(metadata, dict):
        raise TypeError("metadata must be a dictionary when provided")

    detector_ids = metadata.get("detector_ids")
    if not isinstance(detector_ids, torch.Tensor):
        raise TypeError("metadata['detector_ids'] must be a tensor")
    detector_ids = detector_ids.reshape(-1).to(device=device, dtype=torch.long)
    if int(detector_ids.numel()) != raw_count:
        raise ValueError(
            "metadata detector count does not match query_points: "
            f"{detector_ids.numel()} != {raw_count}"
        )
    if raw_count and bool((detector_ids < 0).any()):
        raise ValueError("metadata detector_ids must be non-negative")

    names_value = metadata.get("detector_names")
    if names_value is None:
        detector_count = int(detector_ids.max().item()) + 1 if raw_count else 1
        detector_names = [f"detector_{index}" for index in range(detector_count)]
    elif isinstance(names_value, (list, tuple)) and all(
        isinstance(name, str) and name for name in names_value
    ):
        detector_names = list(names_value)
    else:
        raise TypeError("metadata['detector_names'] must be a sequence of names")
    if not detector_names:
        raise ValueError("metadata detector_names cannot be empty")
    if raw_count and int(detector_ids.max().item()) >= len(detector_names):
        raise ValueError("metadata detector_ids reference a missing detector name")

    scores_value = metadata.get("detector_scores")
    if scores_value is None:
        detector_scores = torch.full(
            (raw_count,), float("nan"), dtype=torch.float32, device=device
        )
    elif isinstance(scores_value, torch.Tensor):
        detector_scores = scores_value.reshape(-1).to(device=device, dtype=torch.float32)
        if int(detector_scores.numel()) != raw_count:
            raise ValueError(
                "metadata score count does not match query_points: "
                f"{detector_scores.numel()} != {raw_count}"
            )
    else:
        raise TypeError("metadata['detector_scores'] must be a tensor when provided")
    return detector_ids, detector_names, detector_scores


def _detector_counts(
    detector_ids: torch.Tensor, detector_names: list[str]
) -> dict[str, int]:
    counts = Counter(int(value) for value in detector_ids.detach().cpu().tolist())
    return {
        name: int(counts.get(index, 0))
        for index, name in enumerate(detector_names)
    }


def _spatial_grid_shape(
    max_query_pts: int, image_height: float, image_width: float
) -> tuple[int, int]:
    """Return an aspect-aware grid with no more cells than the point cap."""

    row_count = max(
        1,
        min(
            max_query_pts,
            int(round(math.sqrt(max_query_pts * image_height / image_width))),
        ),
    )
    column_count = max(1, max_query_pts // row_count)
    return row_count, column_count


def _spatial_balanced_indices(
    query_points: torch.Tensor,
    max_query_pts: int,
    detector_ids: torch.Tensor,
    detector_scores: torch.Tensor,
    *,
    image_size: tuple[int, int] | None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Select deterministic, detector-aware grid coverage on CPU-sized pools."""

    raw_count = int(query_points.shape[1])
    if raw_count == 0:
        return torch.empty(0, dtype=torch.long, device=query_points.device), {
            "rounded_duplicate_candidates": 0,
            "spatial_grid_rows": 1,
            "spatial_grid_columns": 1,
            "raw_occupied_grid_cells": 0,
            "selected_occupied_grid_cells": 0,
        }
    if not bool(torch.isfinite(query_points).all()):
        raise ValueError("spatial_balanced query points must all be finite")

    points_cpu = query_points[0].detach().to(device="cpu", dtype=torch.float64)
    ids_cpu = detector_ids.detach().to(device="cpu", dtype=torch.long)
    scores_cpu = detector_scores.detach().to(device="cpu", dtype=torch.float64)
    rounded_cpu = points_cpu.round().to(dtype=torch.long)

    if image_size is None:
        min_xy = points_cpu.min(dim=0).values
        max_xy = points_cpu.max(dim=0).values
        image_width = max(1.0, float((max_xy[0] - min_xy[0]).item()) + 1.0)
        image_height = max(1.0, float((max_xy[1] - min_xy[1]).item()) + 1.0)
        origin_x = float(min_xy[0].item())
        origin_y = float(min_xy[1].item())
    else:
        if (
            not isinstance(image_size, tuple)
            or len(image_size) != 2
            or any(isinstance(value, bool) or not isinstance(value, int) for value in image_size)
            or image_size[0] <= 0
            or image_size[1] <= 0
        ):
            raise ValueError("image_size must be a (positive height, positive width) tuple")
        image_height = float(image_size[0])
        image_width = float(image_size[1])
        origin_x = 0.0
        origin_y = 0.0

    grid_rows, grid_columns = _spatial_grid_shape(
        max_query_pts, image_height, image_width
    )
    normalized_x = (points_cpu[:, 0] - origin_x) / image_width
    normalized_y = (points_cpu[:, 1] - origin_y) / image_height
    cell_columns = torch.floor(normalized_x * grid_columns).to(torch.long)
    cell_rows = torch.floor(normalized_y * grid_rows).to(torch.long)
    cell_columns.clamp_(0, grid_columns - 1)
    cell_rows.clamp_(0, grid_rows - 1)

    pools: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    rounded_keys: list[tuple[int, int]] = []
    occupied_cells: set[tuple[int, int]] = set()
    for index in range(raw_count):
        row = int(cell_rows[index].item())
        column = int(cell_columns[index].item())
        detector = int(ids_cpu[index].item())
        pools[(row, column, detector)].append(index)
        occupied_cells.add((row, column))
        rounded_keys.append(
            (int(rounded_cpu[index, 0].item()), int(rounded_cpu[index, 1].item()))
        )

    # Deterministic farthest priority within every cell. Detector confidence is
    # only a tie-breaker; no image GT or downstream reconstruction metric enters
    # this policy.
    for (row, column, _detector), indices in pools.items():
        center_x = origin_x + (column + 0.5) * image_width / grid_columns
        center_y = origin_y + (row + 0.5) * image_height / grid_rows

        def priority(index: int) -> tuple[float, float, int]:
            delta_x = float(points_cpu[index, 0].item()) - center_x
            delta_y = float(points_cpu[index, 1].item()) - center_y
            distance = delta_x * delta_x + delta_y * delta_y
            score = float(scores_cpu[index].item())
            finite_score = score if math.isfinite(score) else float("-inf")
            return (-distance, -finite_score, index)

        indices.sort(key=priority)

    # Visit outer grid cells first, then round-robin every occupied cell. Since
    # grid_rows*grid_columns <= cap, the first sweep preserves one candidate per
    # occupied cell whenever rounded-coordinate uniqueness permits it.
    image_center_row = (grid_rows - 1) / 2.0
    image_center_column = (grid_columns - 1) / 2.0
    ordered_cells = sorted(
        occupied_cells,
        key=lambda cell: (
            -(
                (cell[0] - image_center_row) ** 2
                + (cell[1] - image_center_column) ** 2
            ),
            cell[0],
            cell[1],
        ),
    )
    detector_values = sorted(set(int(value) for value in ids_cpu.tolist()))
    cursors: dict[tuple[int, int, int], int] = defaultdict(int)
    selected: list[int] = []
    selected_keys: set[tuple[int, int]] = set()
    sweep = 0
    while len(selected) < max_query_pts:
        made_progress = False
        for cell_rank, (row, column) in enumerate(ordered_cells):
            if len(selected) >= max_query_pts:
                break
            rotation = (sweep + cell_rank) % len(detector_values)
            detector_order = (
                detector_values[rotation:] + detector_values[:rotation]
            )
            chosen: int | None = None
            for detector in detector_order:
                pool_key = (row, column, detector)
                candidates = pools.get(pool_key, [])
                cursor = cursors[pool_key]
                while cursor < len(candidates):
                    candidate = candidates[cursor]
                    cursor += 1
                    if rounded_keys[candidate] not in selected_keys:
                        chosen = candidate
                        break
                cursors[pool_key] = cursor
                if chosen is not None:
                    break
            if chosen is not None:
                selected.append(chosen)
                selected_keys.add(rounded_keys[chosen])
                made_progress = True
        if not made_progress:
            break
        sweep += 1

    selected_indices = torch.tensor(
        selected, dtype=torch.long, device=query_points.device
    )
    selected_cells = {
        (int(cell_rows[index].item()), int(cell_columns[index].item()))
        for index in selected
    }
    return selected_indices, {
        "rounded_duplicate_candidates": raw_count - len(set(rounded_keys)),
        "spatial_grid_rows": grid_rows,
        "spatial_grid_columns": grid_columns,
        "raw_occupied_grid_cells": len(occupied_cells),
        "selected_occupied_grid_cells": len(selected_cells),
    }
