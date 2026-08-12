"""Measurement-only VGGT input construction for GS2CI.

Energy-Normalized Initialization is used for low multiplexing. Adaptive
Mask-Decoding Initialization estimates every temporal view from the SCI
measurement and actual mask stack when multiplexing is high. It has no camera,
focal-length, reconstruction, learned-model, or ground-truth input.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from typing import Any, Literal

import cv2
import numpy as np


ProxyMode = Literal["auto", "energy-normalized", "adaptive-mask-decoding"]

DEFAULT_MULTIPLEXING_THRESHOLD = 4.0
DEFAULT_LOCAL_WINDOW_SIZES = (
    3,
    5,
    7,
    9,
    11,
    13,
    15,
    17,
    21,
    25,
    31,
    41,
    57,
    81,
)
DEFAULT_CONDITION_MULTIPLIER = 2.0
DEFAULT_MIN_INFORMATION_EIGENVALUE = 1.0
DEFAULT_RIDGE_RATIO = 0.001
DEFAULT_SOLVE_BLOCK_PIXELS = 4096
MAX_WINDOW_SIZE = int(np.iinfo(np.uint16).max)


def mean_measurement_multiplicity(masks: np.ndarray) -> float:
    """Return the mean number (or total weight) of masks active per pixel."""

    mask_array = np.asarray(masks, dtype=np.float64)
    if mask_array.ndim != 3 or mask_array.shape[0] < 2:
        raise ValueError(f"Expected at least two masks with shape NxHxW, got {mask_array.shape}")
    if not np.isfinite(mask_array).all() or np.any(mask_array < 0.0) or np.any(mask_array > 1.0):
        raise ValueError("Mask transmission weights must be finite and lie in [0,1]")
    return float(mask_array.sum(axis=0, dtype=np.float64).mean())


def select_proxy_mode(
    masks: np.ndarray,
    requested: ProxyMode = "auto",
    multiplexing_threshold: float = DEFAULT_MULTIPLEXING_THRESHOLD,
) -> tuple[Literal["energy-normalized", "adaptive-mask-decoding"], float]:
    """Select one named initialization from the measured mask overlap."""

    if requested not in ("auto", "energy-normalized", "adaptive-mask-decoding"):
        raise ValueError(f"Unsupported VGGT proxy mode: {requested!r}")
    if not math.isfinite(float(multiplexing_threshold)) or multiplexing_threshold <= 0.0:
        raise ValueError("multiplexing_threshold must be finite and positive")
    multiplicity = mean_measurement_multiplicity(masks)
    if requested == "auto":
        selected = (
            "adaptive-mask-decoding"
            if multiplicity >= float(multiplexing_threshold)
            else "energy-normalized"
        )
    else:
        selected = requested
    return selected, multiplicity


def _validate_window_sizes(window_sizes: Sequence[int]) -> tuple[int, ...]:
    if isinstance(window_sizes, (str, bytes)) or not window_sizes:
        raise ValueError("window_sizes must be a non-empty integer sequence")
    validated: list[int] = []
    for value in window_sizes:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"Window sizes must be integers, got {value!r}")
        value = int(value)
        if value < 3 or value % 2 != 1 or value > MAX_WINDOW_SIZE:
            raise ValueError(f"Window size must be an odd integer in [3,{MAX_WINDOW_SIZE}], got {value}")
        if validated and value <= validated[-1]:
            raise ValueError("Window sizes must be strictly increasing")
        validated.append(value)
    return tuple(validated)


def _generate_window_schedule(first: int, maximum: int, growth_factor: float = 1.5) -> tuple[int, ...]:
    if first == maximum:
        return (first,)
    _validate_window_sizes((first, maximum))
    if not math.isfinite(growth_factor) or growth_factor <= 1.0:
        raise ValueError("growth_factor must be finite and greater than one")
    schedule = [first]
    while schedule[-1] < maximum:
        proposed = int(math.ceil(schedule[-1] * growth_factor))
        if proposed % 2 == 0:
            proposed += 1
        proposed = max(proposed, schedule[-1] + 2)
        schedule.append(min(proposed, maximum))
    return tuple(schedule)


def _extend_windows_to_cover_image(
    window_sizes: Sequence[int], height: int, width: int
) -> tuple[int, ...]:
    windows = _validate_window_sizes(window_sizes)
    if height <= 0 or width <= 0:
        raise ValueError(f"Image dimensions must be positive, got {(height, width)}")
    covering_window = max(3, 2 * max(height - 1, width - 1) + 1)
    if covering_window > MAX_WINDOW_SIZE:
        raise ValueError(f"Image requires a window larger than {MAX_WINDOW_SIZE}")
    if windows[-1] >= covering_window:
        return windows
    extension = _generate_window_schedule(windows[-1], covering_window)
    return (*windows[:-1], *extension)


def _validate_local_inputs(
    measurement: np.ndarray,
    masks: np.ndarray,
    *,
    window_sizes: Sequence[int],
    min_information_eigenvalue: float,
    ridge_ratio: float,
    solve_block_pixels: int,
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
    measurement_array = np.asarray(measurement, dtype=np.float64)
    mask_array = np.asarray(masks, dtype=np.float64)
    windows = _validate_window_sizes(window_sizes)
    if measurement_array.ndim != 3 or measurement_array.shape[-1] < 1:
        raise ValueError(f"Expected measurement with shape HxWxC, got {measurement_array.shape}")
    if mask_array.ndim != 3 or mask_array.shape[0] < 2:
        raise ValueError(f"Expected masks with shape NxHxW, got {mask_array.shape}")
    if mask_array.shape[1:] != measurement_array.shape[:2]:
        raise ValueError(f"Mask/measurement shape mismatch: {mask_array.shape} vs {measurement_array.shape}")
    if not np.isfinite(measurement_array).all() or np.any(measurement_array < 0.0):
        raise ValueError("Measurement must be finite and non-negative")
    if not np.isfinite(mask_array).all() or np.any(mask_array < 0.0) or np.any(mask_array > 1.0):
        raise ValueError("Mask transmission weights must be finite and lie in [0,1]")
    if not math.isfinite(float(min_information_eigenvalue)) or min_information_eigenvalue <= 0.0:
        raise ValueError("min_information_eigenvalue must be finite and positive")
    if not math.isfinite(float(ridge_ratio)) or ridge_ratio <= 0.0:
        raise ValueError("ridge_ratio must be finite and positive")
    if isinstance(solve_block_pixels, bool) or not isinstance(solve_block_pixels, int) or solve_block_pixels <= 0:
        raise ValueError("solve_block_pixels must be a positive integer")

    mask_weight_sum = mask_array.sum(axis=0, dtype=np.float64)
    tolerance = 1e-6 + 1e-6 * np.maximum(mask_weight_sum, 1.0)
    if np.any(measurement_array > mask_weight_sum[..., None] + tolerance[..., None]):
        raise ValueError(
            "Measurement exceeds the physical sum-of-mask bound. "
            "Provide a measurement in the same [0,1] radiometric scale as the latent frames."
        )
    return measurement_array, mask_array, windows


def _iter_blocks(height: int, width: int, maximum_pixels: int) -> Iterator[tuple[int, int, int, int]]:
    block_width = min(width, maximum_pixels)
    block_rows = max(1, maximum_pixels // block_width)
    for row_start in range(0, height, block_rows):
        row_end = min(height, row_start + block_rows)
        for column_start in range(0, width, block_width):
            column_end = min(width, column_start + block_width)
            yield row_start, row_end, column_start, column_end


def _clipped_box_sum(
    source: np.ndarray,
    *,
    window_size: int,
    row_offset: int,
    column_offset: int,
    output_rows: int,
    output_columns: int,
) -> np.ndarray:
    filtered = cv2.boxFilter(
        source,
        ddepth=-1,
        ksize=(window_size, window_size),
        normalize=False,
        borderType=cv2.BORDER_CONSTANT,
    )
    result = filtered[
        row_offset : row_offset + output_rows,
        column_offset : column_offset + output_columns,
    ]
    if result.shape != (output_rows, output_columns):
        raise RuntimeError(f"Internal local-window crop mismatch: {result.shape}")
    return result


def _local_gram(
    mask_tile: np.ndarray,
    selected_indices: np.ndarray,
    *,
    window_size: int,
    row_offset: int,
    column_offset: int,
    output_rows: int,
    output_columns: int,
) -> np.ndarray:
    frame_count = mask_tile.shape[0]
    gram = np.empty((selected_indices.size, frame_count, frame_count), dtype=np.float64)
    for first in range(frame_count):
        for second in range(first, frame_count):
            values = _clipped_box_sum(
                mask_tile[first] * mask_tile[second],
                window_size=window_size,
                row_offset=row_offset,
                column_offset=column_offset,
                output_rows=output_rows,
                output_columns=output_columns,
            ).reshape(-1)[selected_indices]
            gram[:, first, second] = values
            gram[:, second, first] = values
    return gram


def _local_rhs(
    mask_tile: np.ndarray,
    measurement_tile: np.ndarray,
    selected_indices: np.ndarray,
    *,
    window_size: int,
    row_offset: int,
    column_offset: int,
    output_rows: int,
    output_columns: int,
) -> np.ndarray:
    frame_count = mask_tile.shape[0]
    channel_count = measurement_tile.shape[-1]
    rhs = np.empty((selected_indices.size, frame_count, channel_count), dtype=np.float64)
    for frame_index in range(frame_count):
        for channel_index in range(channel_count):
            values = _clipped_box_sum(
                mask_tile[frame_index] * measurement_tile[..., channel_index],
                window_size=window_size,
                row_offset=row_offset,
                column_offset=column_offset,
                output_rows=output_rows,
                output_columns=output_columns,
            ).reshape(-1)
            rhs[:, frame_index, channel_index] = values[selected_indices]
    return rhs


def _global_mask_condition(masks: np.ndarray) -> float:
    flattened = masks.reshape(masks.shape[0], -1).astype(np.float64, copy=False)
    condition = float(np.linalg.cond(flattened @ flattened.T))
    if not math.isfinite(condition) or condition < 1.0:
        raise ValueError("The global mask coding matrix is rank deficient or numerically invalid")
    return condition


def build_adaptive_mask_vggt_proxy(
    measurement: np.ndarray,
    masks: np.ndarray,
    *,
    window_sizes: Sequence[int] = DEFAULT_LOCAL_WINDOW_SIZES,
    condition_multiplier: float = DEFAULT_CONDITION_MULTIPLIER,
    min_information_eigenvalue: float = DEFAULT_MIN_INFORMATION_EIGENVALUE,
    ridge_ratio: float = DEFAULT_RIDGE_RATIO,
    solve_block_pixels: int = DEFAULT_SOLVE_BLOCK_PIXELS,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Decode temporal VGGT inputs using only a measurement and actual masks.

    At each pixel the smallest candidate neighborhood is used whose raw mask
    Gram matrix is full rank, contains enough information in its weakest
    direction, and is not substantially worse conditioned than the global
    acquisition operator.  The accepted local system is then ridge-stabilized
    and solved independently for all color channels.
    """

    measurement_array, mask_array, requested_windows = _validate_local_inputs(
        measurement,
        masks,
        window_sizes=window_sizes,
        min_information_eigenvalue=min_information_eigenvalue,
        ridge_ratio=ridge_ratio,
        solve_block_pixels=solve_block_pixels,
    )
    if not math.isfinite(float(condition_multiplier)) or condition_multiplier < 1.0:
        raise ValueError("condition_multiplier must be finite and at least one")
    global_condition = _global_mask_condition(mask_array)
    condition_cap = float(condition_multiplier) * global_condition

    frame_count, height, width = mask_array.shape
    channel_count = measurement_array.shape[-1]
    windows = _extend_windows_to_cover_image(requested_windows, height, width)
    decoded = np.empty((frame_count, height, width, channel_count), dtype=np.float32)
    selected_window_map = np.zeros((height, width), dtype=np.uint16)
    selected_counts = {window: 0 for window in windows}
    floating_epsilon = np.finfo(np.float64).eps
    floating_tiny = np.finfo(np.float64).tiny
    solved_count = 0

    for row_start, row_end, column_start, column_end in _iter_blocks(
        height, width, solve_block_pixels
    ):
        output_rows = row_end - row_start
        output_columns = column_end - column_start
        system_count = output_rows * output_columns
        unresolved = np.ones(system_count, dtype=bool)

        for window_size in windows:
            if not np.any(unresolved):
                break
            radius = window_size // 2
            image_rows = np.arange(row_start, row_end, dtype=np.int64)
            image_columns = np.arange(column_start, column_end, dtype=np.int64)
            unique_rows = np.minimum(height, image_rows + radius + 1) - np.maximum(0, image_rows - radius)
            unique_columns = np.minimum(width, image_columns + radius + 1) - np.maximum(
                0, image_columns - radius
            )
            unique_samples = (unique_rows[:, None] * unique_columns[None, :]).reshape(-1)
            spectral_indices = np.flatnonzero(unresolved & (unique_samples >= frame_count))
            if spectral_indices.size == 0:
                continue

            tile_row_start = max(0, row_start - radius)
            tile_row_end = min(height, row_end + radius)
            tile_column_start = max(0, column_start - radius)
            tile_column_end = min(width, column_end + radius)
            row_offset = row_start - tile_row_start
            column_offset = column_start - tile_column_start
            mask_tile = mask_array[:, tile_row_start:tile_row_end, tile_column_start:tile_column_end]
            measurement_tile = measurement_array[
                tile_row_start:tile_row_end, tile_column_start:tile_column_end, :
            ]
            gram = _local_gram(
                mask_tile,
                spectral_indices,
                window_size=window_size,
                row_offset=row_offset,
                column_offset=column_offset,
                output_rows=output_rows,
                output_columns=output_columns,
            )
            eigenvalues = np.linalg.eigvalsh(gram)
            minimum = eigenvalues[:, 0]
            maximum = eigenvalues[:, -1]
            rank_tolerance = np.maximum(maximum * frame_count * floating_epsilon, floating_tiny)
            full_rank = minimum > rank_tolerance
            condition = np.full(spectral_indices.size, np.inf, dtype=np.float64)
            condition[full_rank] = maximum[full_rank] / minimum[full_rank]
            accepted = (
                full_rank
                & (minimum >= float(min_information_eigenvalue))
                & (condition <= condition_cap)
            )
            if not np.any(accepted):
                continue

            accepted_in_spectrum = np.flatnonzero(accepted)
            accepted_flat = spectral_indices[accepted_in_spectrum]
            local_rows, local_columns = np.unravel_index(
                accepted_flat, (output_rows, output_columns)
            )
            target_rows = row_start + local_rows
            target_columns = column_start + local_columns
            selected_gram = gram[accepted_in_spectrum].copy()
            selected_rhs = _local_rhs(
                mask_tile,
                measurement_tile,
                accepted_flat,
                window_size=window_size,
                row_offset=row_offset,
                column_offset=column_offset,
                output_rows=output_rows,
                output_columns=output_columns,
            )
            local_ridge = float(ridge_ratio) * np.trace(selected_gram, axis1=1, axis2=2) / frame_count
            diagonal = np.arange(frame_count)
            selected_gram[:, diagonal, diagonal] += local_ridge[:, None]
            try:
                solution = np.linalg.solve(selected_gram, selected_rhs)
            except np.linalg.LinAlgError as error:
                raise RuntimeError("A selected local mask system could not be solved") from error
            if not np.isfinite(solution).all():
                raise RuntimeError("Local mask solve produced non-finite values")
            decoded[:, target_rows, target_columns, :] = solution.transpose(1, 0, 2)
            selected_window_map[target_rows, target_columns] = window_size
            unresolved[accepted_flat] = False
            accepted_count = int(accepted_flat.size)
            selected_counts[window_size] += accepted_count
            solved_count += accepted_count

        if np.any(unresolved):
            first = int(np.flatnonzero(unresolved)[0])
            local_row, local_column = np.unravel_index(first, (output_rows, output_columns))
            coordinate = (row_start + int(local_row), column_start + int(local_column))
            raise RuntimeError(
                f"Local mask coding remains unidentifiable at pixel {coordinate} after window {windows[-1]}; "
                "no prior-filled fallback was applied"
            )

    if solved_count != height * width or np.any(selected_window_map == 0) or not np.isfinite(decoded).all():
        raise RuntimeError("Local measurement-only VGGT proxy construction was incomplete")

    diagnostics: dict[str, Any] = {
        "method": "adaptive_mask_decoding_initialization",
        "input_contract": ["measurement", "actual_masks"],
        "external_prior_used": False,
        "camera_or_focal_input_used": False,
        "ground_truth_used": False,
        "learned_sci_model_used": False,
        "frame_count_inferred_from_masks": int(frame_count),
        "global_actual_mask_gram_condition": global_condition,
        "local_condition_cap": condition_cap,
        "condition_multiplier": float(condition_multiplier),
        "min_information_eigenvalue": float(min_information_eigenvalue),
        "ridge_ratio": float(ridge_ratio),
        "requested_window_sizes": list(requested_windows),
        "effective_window_sizes": list(windows),
        "selected_window_counts": {str(key): value for key, value in selected_counts.items()},
        "selected_window_minimum": int(selected_window_map.min()),
        "selected_window_maximum": int(selected_window_map.max()),
        "solved_pixel_count": solved_count,
        "boundary_handling": "clipped_to_unique_in_image_samples",
        "fallback_prior_applied": False,
    }
    return decoded, selected_window_map, diagnostics
