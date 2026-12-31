"""Pixel overlap and physical surface metrics for binary 2-D masks."""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
    correlate,
    distance_transform_edt,
)

from ._vendor.surface_distance import lookup_tables as _lookup_tables
from ._vendor.surface_distance import metrics as _surface_metrics


def surface(mask: np.ndarray) -> np.ndarray:
    """Extract the inner boundary of a boolean 2-D mask."""
    if not mask.any():
        return np.zeros_like(mask, dtype=bool)
    return mask ^ binary_erosion(mask)


def boundary_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    valid: np.ndarray | None = None,
    ignore_halo_px: int = 1,
) -> tuple[float, float]:
    """HD95 and ASSD with ignore-aware surface filtering.

    Surfaces are extracted from the original masks (not from masks pre-masked
    with the valid map, which would carve artificial boundaries along ignore
    regions).  Surface pixels inside the ignore region or its square halo of
    ``ignore_halo_px`` pixels are then excluded, and distances are recomputed
    between the retained surfaces.  This mirrors the ignore policy already
    used by ``nsd_values``.  When ``valid`` is None, all pixels are valid and
    the result is identical to the unfiltered computation.
    """
    if not pred.any() and not gt.any():
        return 0.0, 0.0
    diagonal = float(math.hypot(gt.shape[0], gt.shape[1]))
    if not pred.any() or not gt.any():
        return diagonal, diagonal
    pred_surface = surface(pred)
    gt_surface = surface(gt)
    if valid is not None:
        ignored = ~np.asarray(valid, dtype=bool)
        if ignored.any() and ignore_halo_px > 0:
            width = 2 * ignore_halo_px + 1
            ignored_halo = binary_dilation(
                ignored, structure=np.ones((width, width), dtype=bool)
            )
        else:
            ignored_halo = ignored
        pred_surface = pred_surface & ~ignored_halo
        gt_surface = gt_surface & ~ignored_halo
    if not pred_surface.any() or not gt_surface.any():
        return diagonal, diagonal
    pred_to_gt = distance_transform_edt(~gt_surface)[pred_surface]
    gt_to_pred = distance_transform_edt(~pred_surface)[gt_surface]
    distances = np.concatenate([pred_to_gt, gt_to_pred])
    return float(np.percentile(distances, 95)), float(
        (pred_to_gt.mean() + gt_to_pred.mean()) / 2.0
    )


DEFAULT_NSD_TAUS_MM = (0.25, 0.50, 1.00)
DEFAULT_NSD_IGNORE_DILATION_RADIUS_PX = 1

_NSD_DIAGNOSTIC_KEYS = (
    "gt_contour_length_mm",
    "pred_contour_length_mm",
    "gt_contour_elements",
    "pred_contour_elements",
    "ignored_gt_contour_elements",
    "ignored_pred_contour_elements",
    "both_empty",
    "gt_empty",
    "pred_empty",
    "ignore_pixels",
)


def nsd_metric_keys(taus_mm: tuple[float, ...] = DEFAULT_NSD_TAUS_MM) -> list[str]:
    """Return the result-key names that :func:`nsd_values` produces for ``taus_mm``."""
    return [f"nsd_{tau:.2f}mm" for tau in taus_mm]


def _surface_distances_with_coordinates(
    mask_gt: np.ndarray,
    mask_pred: np.ndarray,
    spacing_mm: tuple[float, float],
) -> dict[str, np.ndarray]:
    """Compute surface distances while retaining contour coordinates.

    The distance and contour-length calculations follow the vendored DeepMind
    ``surface-distance`` 0.1 implementation. ``coords_*`` are the coordinates of
    the 2-D contour elements in the cropped grid; their adjacent voxel indices
    are used only to apply the ignore-region filter.
    """

    mask_gt = np.ascontiguousarray(mask_gt, dtype=bool)
    mask_pred = np.ascontiguousarray(mask_pred, dtype=bool)
    if mask_gt.ndim != 2 or mask_pred.ndim != 2 or mask_gt.shape != mask_pred.shape:
        raise ValueError(
            f"Expected equal 2-D masks, got {mask_gt.shape} and {mask_pred.shape}"
        )

    bbox_min, bbox_max = _surface_metrics._compute_bounding_box(mask_gt | mask_pred)
    if bbox_min is None:
        empty = np.asarray([], dtype=float)
        empty_coords = np.empty((0, 2), dtype=np.int64)
        return {
            "distances_gt_to_pred": empty,
            "distances_pred_to_gt": empty,
            "surfel_areas_gt": empty,
            "surfel_areas_pred": empty,
            "coords_gt": empty_coords,
            "coords_pred": empty_coords.copy(),
            "bbox_min": np.asarray([0, 0], dtype=int),
        }

    cropmask_gt = _surface_metrics._crop_to_bounding_box(mask_gt, bbox_min, bbox_max)
    cropmask_pred = _surface_metrics._crop_to_bounding_box(
        mask_pred, bbox_min, bbox_max
    )
    kernel = _lookup_tables.ENCODE_NEIGHBOURHOOD_2D_KERNEL
    code_gt = correlate(cropmask_gt.astype(np.uint8), kernel, mode="constant", cval=0)
    code_pred = correlate(
        cropmask_pred.astype(np.uint8), kernel, mode="constant", cval=0
    )
    borders_gt = (code_gt != 0) & (code_gt != 15)
    borders_pred = (code_pred != 0) & (code_pred != 15)

    if borders_gt.any():
        distmap_gt = distance_transform_edt(~borders_gt, sampling=spacing_mm)
    else:
        distmap_gt = np.inf * np.ones(borders_gt.shape, dtype=float)
    if borders_pred.any():
        distmap_pred = distance_transform_edt(~borders_pred, sampling=spacing_mm)
    else:
        distmap_pred = np.inf * np.ones(borders_pred.shape, dtype=float)

    length_table = _lookup_tables.create_table_neighbour_code_to_contour_length(
        spacing_mm
    )
    length_map_gt = length_table[code_gt]
    length_map_pred = length_table[code_pred]
    distances_gt_to_pred = distmap_pred[borders_gt]
    distances_pred_to_gt = distmap_gt[borders_pred]
    lengths_gt = length_map_gt[borders_gt]
    lengths_pred = length_map_pred[borders_pred]
    coords_gt = np.argwhere(borders_gt).astype(np.int64)
    coords_pred = np.argwhere(borders_pred).astype(np.int64)

    # The upstream implementation sorts distances together with their weights.
    # Sorting is not required for NSD itself, but retaining the same convention
    # makes the output directly comparable to the official arrays.
    if distances_gt_to_pred.size:
        order = np.lexsort((lengths_gt, distances_gt_to_pred))
        distances_gt_to_pred, lengths_gt, coords_gt = (
            distances_gt_to_pred[order],
            lengths_gt[order],
            coords_gt[order],
        )
    if distances_pred_to_gt.size:
        order = np.lexsort((lengths_pred, distances_pred_to_gt))
        distances_pred_to_gt, lengths_pred, coords_pred = (
            distances_pred_to_gt[order],
            lengths_pred[order],
            coords_pred[order],
        )

    return {
        "distances_gt_to_pred": distances_gt_to_pred,
        "distances_pred_to_gt": distances_pred_to_gt,
        "surfel_areas_gt": lengths_gt,
        "surfel_areas_pred": lengths_pred,
        "coords_gt": coords_gt,
        "coords_pred": coords_pred,
        "bbox_min": np.asarray(bbox_min),
    }


def _boundary_element_is_ignored(
    coords: np.ndarray,
    bbox_min: np.ndarray,
    ignored_dilated: np.ndarray,
) -> np.ndarray:
    """Mark contour elements touching ignored pixels or their 1-pixel halo.

    An official 2-D contour element sits at a corner of a 2 x 2 voxel
    neighbourhood. We remove it when any in-frame voxel in that neighbourhood
    belongs to the dilated ignore region. This avoids creating artificial
    boundaries by zeroing the mask before contour extraction.
    """

    if not coords.size or not ignored_dilated.any():
        return np.zeros(coords.shape[0], dtype=bool)

    # The official neighbourhood at output corner (r, c) uses voxel rows
    # (r-1, r) and columns (c-1, c), relative to the cropped bounding box.
    # One-pixel padding makes the vectorized lookup valid at image borders.
    ignored_padded = np.pad(ignored_dilated, ((1, 1), (1, 1)), mode="constant")
    row0 = bbox_min[0] + coords[:, 0] - 1 + 1
    row1 = row0 + 1
    col0 = bbox_min[1] + coords[:, 1] - 1 + 1
    col1 = col0 + 1
    row0 = np.clip(row0, 0, ignored_padded.shape[0] - 1)
    row1 = np.clip(row1, 0, ignored_padded.shape[0] - 1)
    col0 = np.clip(col0, 0, ignored_padded.shape[1] - 1)
    col1 = np.clip(col1, 0, ignored_padded.shape[1] - 1)
    return (
        ignored_padded[row0, col0]
        | ignored_padded[row0, col1]
        | ignored_padded[row1, col0]
        | ignored_padded[row1, col1]
    )


def nsd_values(
    pred: np.ndarray,
    gt: np.ndarray,
    valid: np.ndarray,
    mm_per_px: float,
    taus_mm: tuple[float, ...] = DEFAULT_NSD_TAUS_MM,
    ignore_dilation_radius_px: int = DEFAULT_NSD_IGNORE_DILATION_RADIUS_PX,
) -> dict[str, float | int | bool]:
    """Compute contour-length-weighted normalized surface Dice (NSD).

    Implements the NSD definition of Nikolov et al. (2021) using the official
    DeepMind ``surface-distance`` 0.1 marching-square implementation (vendored,
    unmodified): contour elements are weighted by their physical contour length
    and compared against the distance tolerance ``taus_mm``. The extension over
    the official ``compute_surface_dice_at_tolerance`` is an ignore-aware
    contour filter: contour elements that touch ignored pixels (or their
    1-pixel halo, ``ignore_dilation_radius_px``) are removed from both the
    numerator and the denominator instead of zeroing the mask before contour
    extraction. When both contours are empty the NSD is 1; when exactly one is
    empty it is 0. ``pred`` and ``gt`` must share the same shape; resize
    predictions with nearest-neighbour interpolation beforehand.
    """

    if not np.isfinite(mm_per_px) or mm_per_px <= 0:
        raise ValueError(f"Invalid mm_per_px: {mm_per_px}")
    ignored = ~np.asarray(valid, dtype=bool)
    if ignored.any() and ignore_dilation_radius_px:
        structure = np.ones((2 * ignore_dilation_radius_px + 1,) * 2, dtype=bool)
        ignored_dilated = binary_dilation(ignored, structure=structure)
    else:
        ignored_dilated = ignored

    # Deliberately use the unmasked masks here. Boundaries and distances are
    # obtained first; ignored contour elements are removed only in the sums.
    surface_distances = _surface_distances_with_coordinates(
        gt.astype(bool), pred.astype(bool), (mm_per_px, mm_per_px)
    )
    bbox_min = surface_distances.get("bbox_min", np.asarray([0, 0], dtype=int))
    ignore_gt = _boundary_element_is_ignored(
        surface_distances["coords_gt"], bbox_min, ignored_dilated
    )
    ignore_pred = _boundary_element_is_ignored(
        surface_distances["coords_pred"], bbox_min, ignored_dilated
    )

    distances_gt = surface_distances["distances_gt_to_pred"]
    distances_pred = surface_distances["distances_pred_to_gt"]
    lengths_gt = surface_distances["surfel_areas_gt"]
    lengths_pred = surface_distances["surfel_areas_pred"]
    distances_gt = distances_gt[~ignore_gt]
    lengths_gt = lengths_gt[~ignore_gt]
    distances_pred = distances_pred[~ignore_pred]
    lengths_pred = lengths_pred[~ignore_pred]
    total_gt = float(lengths_gt.sum())
    total_pred = float(lengths_pred.sum())
    result: dict[str, float | int | bool] = {
        "gt_contour_length_mm": total_gt,
        "pred_contour_length_mm": total_pred,
        "gt_contour_elements": int(lengths_gt.size),
        "pred_contour_elements": int(lengths_pred.size),
        "ignored_gt_contour_elements": int(ignore_gt.sum()),
        "ignored_pred_contour_elements": int(ignore_pred.sum()),
        "both_empty": bool(not gt.any() and not pred.any()),
        "gt_empty": bool(not gt.any()),
        "pred_empty": bool(not pred.any()),
        "ignore_pixels": int(ignored.sum()),
    }
    if total_gt == 0.0 and total_pred == 0.0:
        for tau in taus_mm:
            result[f"nsd_{tau:.2f}mm"] = 1.0
        return result
    if total_gt == 0.0 or total_pred == 0.0:
        for tau in taus_mm:
            result[f"nsd_{tau:.2f}mm"] = 0.0
        return result
    for tau in taus_mm:
        overlap_gt = float(lengths_gt[distances_gt <= tau].sum())
        overlap_pred = float(lengths_pred[distances_pred <= tau].sum())
        result[f"nsd_{tau:.2f}mm"] = (overlap_gt + overlap_pred) / (
            total_gt + total_pred
        )
    return result


MM_KEYS = [
    "hd95_mm",
    "assd_mm",
]


def to_mm_metrics(
    px_result: dict[str, float], px_per_cm: float | None
) -> dict[str, float]:
    """Convert pixel distances to millimetres when calibration is available."""
    if not px_per_cm or float(px_per_cm) <= 0:
        return {"px_per_cm": float("nan"), **{key: float("nan") for key in MM_KEYS}}
    mm = 10.0 / float(px_per_cm)
    return {
        "px_per_cm": float(px_per_cm),
        "hd95_mm": px_result["hd95_pixels"] * mm,
        "assd_mm": px_result["assd_pixels"] * mm,
    }


def compute_binary_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    valid: np.ndarray | None = None,
    px_per_cm: float | None = None,
) -> dict[str, float]:
    """Score aligned 2-D masks on valid pixels with optional physical calibration."""
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    valid = np.ones_like(gt, dtype=bool) if valid is None else valid.astype(bool)
    pred_valid = np.logical_and(pred, valid)
    gt_valid = np.logical_and(gt, valid)
    tp = int(np.logical_and(pred_valid, gt_valid).sum())
    fp = int(np.logical_and(pred_valid, np.logical_and(~gt, valid)).sum())
    fn = int(np.logical_and(np.logical_and(~pred, valid), gt_valid).sum())
    tn = int(
        np.logical_and(np.logical_and(~pred, valid), np.logical_and(~gt, valid)).sum()
    )
    eps = 1e-8
    hd95, assd = boundary_metrics(pred, gt, valid=valid)
    result = {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "dice": float((2 * tp) / (2 * tp + fp + fn + eps)),
        "iou": float(tp / (tp + fp + fn + eps)),
        "precision": float(tp / (tp + fp + eps)),
        "recall": float(tp / (tp + fn + eps)),
        "specificity": float(tn / (tn + fp + eps)),
        "f1": float((2 * tp) / (2 * tp + fp + fn + eps)),
        "hd95_pixels": hd95,
        "assd_pixels": assd,
    }
    result.update(to_mm_metrics(result, px_per_cm))
    if px_per_cm and float(px_per_cm) > 0:
        # NSD uses the unmasked prediction/ground truth: the validity mask only
        # removes ignored contour elements (see nsd_values).
        result.update(nsd_values(pred, gt, valid, 10.0 / float(px_per_cm)))
    else:
        result.update(
            {key: float("nan") for key in (*nsd_metric_keys(), *_NSD_DIAGNOSTIC_KEYS)}
        )
    return result


def mean_std(values: list[float]) -> dict[str, float]:
    """Summarize finite observations using the sample standard deviation."""
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return {"mean": float("nan"), "std": float("nan")}
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if array.size > 1 else 0.0,
    }
