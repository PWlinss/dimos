"""SuperNav 1.5 e44992ce Go2 overlay. NX extraction of the free-area kernel.
Modified 2026-12-29 to omit rendering, serialization and ROS dependencies.
See NOTICE, PRL and LICENSE in this directory.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage as ndi

OCCUPIED = "occupied"
FREE = "free"
UNKNOWN = "unknown"
_CLASS_ORDER = (OCCUPIED, FREE, UNKNOWN, "overlay", "other")


def _segment_free_areas(
    class_grid: np.ndarray,
    min_area_px: int,
    *,
    split_connected_free_space: bool,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    height, width = class_grid.shape
    free_code = _class_code(FREE)
    area_grid = np.zeros((height, width), dtype=np.int32)
    areas: list[dict[str, Any]] = []
    next_id = 1

    components, _ = ndi.label(class_grid == free_code, structure=np.ones((3, 3), dtype=bool))
    component_sizes = np.bincount(components.ravel())
    component_boxes = ndi.find_objects(components) if components.size else []
    for component_id, bounds in enumerate(component_boxes, start=1):
        if bounds is None or component_sizes[component_id] < min_area_px:
            continue
        local = np.argwhere(components[bounds] == component_id)
        local += np.array([bounds[0].start, bounds[1].start])
        segments = _split_free_component(
            class_grid,
            local,
            min_area_px,
            split_connected_free_space=split_connected_free_space,
        )
        for segment in segments:
            if len(segment) < min_area_px:
                continue
            positions = np.asarray(segment)
            area_grid[positions[:, 0], positions[:, 1]] = next_id
            next_id += 1

    counts, row_sums, col_sums, bounds = _label_geometry(area_grid)
    frontier_counts = np.bincount(area_grid[_frontier_mask(class_grid)], minlength=next_id)
    boundary_counts = np.bincount(area_grid[_area_boundary_mask(area_grid)], minlength=next_id)
    for area_id, box in enumerate(bounds, start=1):
        if box is None:
            continue
        count = int(counts[area_id])
        areas.append(
            {
                "id": area_id,
                "pixel_count": count,
                "bbox": [box[0].start, box[1].start, box[0].stop - 1, box[1].stop - 1],
                "centroid": [
                    round(float(row_sums[area_id]) / count, 3),
                    round(float(col_sums[area_id]) / count, 3),
                ],
                "frontier_pixel_count": int(frontier_counts[area_id]),
                "boundary_pixel_count": int(boundary_counts[area_id]),
            }
        )
    return area_grid, areas


def _split_free_component(
    class_grid: np.ndarray,
    pixels: np.ndarray,
    min_area_px: int,
    *,
    split_connected_free_space: bool,
) -> list[np.ndarray]:
    if not split_connected_free_space or len(pixels) < max(4 * min_area_px, 400):
        return [pixels]

    positions = np.asarray(pixels)
    rows, cols = positions[:, 0], positions[:, 1]
    row0 = max(0, int(rows.min()) - 1)
    row1 = min(class_grid.shape[0], int(rows.max()) + 2)
    col0 = max(0, int(cols.min()) - 1)
    col1 = min(class_grid.shape[1], int(cols.max()) + 2)
    mask = np.zeros((row1 - row0, col1 - col0), dtype=bool)
    mask[rows - row0, cols - col0] = True

    distance = ndi.distance_transform_edt(mask)
    if float(distance.max()) < 3.0:
        return [pixels]

    smoothed_distance = ndi.gaussian_filter(distance, sigma=1.0)
    smoothed_distance[~mask] = 0.0
    peak_window = max(15, min(65, round(np.sqrt(len(pixels)) / 3) * 2 + 1))
    peaks = (
        mask
        & (smoothed_distance == ndi.maximum_filter(smoothed_distance, size=peak_window))
        & (distance >= 3.0)
    )
    seed_grid, seed_count = ndi.label(peaks, structure=np.ones((3, 3), dtype=bool))
    if seed_count <= 1:
        return [pixels]

    label_grid = _grow_watershed_labels(mask, smoothed_distance, seed_grid)
    label_grid = _merge_weak_watershed_segments(
        label_grid,
        mask,
        class_grid[row0:row1, col0:col1],
        distance,
        min_area_px,
    )
    segments: list[np.ndarray] = []
    for label in sorted(int(label) for label in np.unique(label_grid) if label > 0):
        segment = np.argwhere(label_grid == label) + np.array([row0, col0])
        if len(segment) >= min_area_px:
            segments.append(segment)
    return segments or [pixels]


def _merge_weak_watershed_segments(
    label_grid: np.ndarray,
    mask: np.ndarray,
    class_grid: np.ndarray,
    distance: np.ndarray,
    min_area_px: int,
) -> np.ndarray:
    labels = label_grid.copy()
    while True:
        stats = _watershed_segment_stats(labels, mask, class_grid, distance)
        if len(stats) <= 1:
            return labels

        weak_labels = [
            label
            for label, stat in stats.items()
            if not _is_stable_watershed_segment(stat, min_area_px)
        ]
        if not weak_labels:
            return labels
        if len(weak_labels) == len(stats):
            return np.where(mask, 1, 0).astype(np.int32)

        label = min(
            weak_labels,
            key=lambda item: (
                float(stats[item]["max_distance"]),
                int(stats[item]["area"]),
            ),
        )
        neighbors = stats[label]["neighbors"]
        if not neighbors:
            labels[labels == label] = 0
            continue
        stable_neighbors = {
            neighbor: contact
            for neighbor, contact in neighbors.items()
            if neighbor in stats and _is_stable_watershed_segment(stats[neighbor], min_area_px)
        }
        candidates = stable_neighbors or neighbors
        target = max(
            candidates,
            key=lambda item: (int(candidates[item]), int(stats[item]["area"])),
        )
        labels[labels == label] = target


def _watershed_segment_stats(
    label_grid: np.ndarray,
    mask: np.ndarray,
    class_grid: np.ndarray,
    distance: np.ndarray,
) -> dict[int, dict[str, Any]]:
    occupied_code = _class_code(OCCUPIED)
    unknown_code = _class_code(UNKNOWN)
    stats: dict[int, dict[str, Any]] = {}
    counts, _, _, boxes = _label_geometry(label_grid)
    size = len(counts)
    adjacent = _neighbor_values(label_grid, fill=-1)
    source = np.broadcast_to(label_grid[..., None], adjacent.shape)
    active = source > 0
    contacts = active & (adjacent > 0) & (adjacent != source)
    exterior = active & (adjacent != source) & (adjacent <= 0) & ~_neighbor_values(mask)
    perimeter = np.bincount(source[contacts | exterior], minlength=size)
    boundary_classes = _neighbor_values(class_grid, fill=-1)
    occupied = np.bincount(source[exterior & (boundary_classes == occupied_code)], minlength=size)
    unknown = np.bincount(source[exterior & (boundary_classes == unknown_code)], minlength=size)
    thick = np.bincount(label_grid[distance >= 5.0], minlength=size)
    maximum = np.zeros(size, dtype=np.float64)
    np.maximum.at(maximum, label_grid.ravel(), distance.ravel())

    neighbors_by_label: dict[int, dict[int, int]] = {}
    if np.any(contacts):
        # Flatten in row/column/offset order, matching the old loop's insertion
        # order. Equal-contact merge choices must retain the same tie-breaks.
        pairs = source[contacts].astype(np.int64) * size + adjacent[contacts]
        unique, first, contact_counts = np.unique(pairs, return_index=True, return_counts=True)
        for index in np.argsort(first):
            label, neighbor = divmod(int(unique[index]), size)
            neighbors_by_label.setdefault(label, {})[neighbor] = int(contact_counts[index])

    for label, box in enumerate(boxes, start=1):
        if box is None:
            continue
        neighbors = neighbors_by_label.get(label, {})
        bbox_area = (box[0].stop - box[0].start) * (box[1].stop - box[1].start)
        area = int(counts[label])
        stats[label] = {
            "area": area,
            "max_distance": float(maximum[label]),
            "thick_count": int(thick[label]),
            "perimeter": int(perimeter[label]),
            "occupied_boundary": int(occupied[label]),
            "unknown_boundary": int(unknown[label]),
            "neighbors": neighbors,
            "max_neighbor_contact": max(neighbors.values(), default=0),
            "compactness": float(area / bbox_area) if bbox_area else 0.0,
        }
    return stats


def _is_stable_watershed_segment(stat: dict[str, Any], min_area_px: int) -> bool:
    area = int(stat["area"])
    perimeter = max(1, int(stat["perimeter"]))
    occupied_ratio = int(stat["occupied_boundary"]) / perimeter
    unknown_ratio = int(stat["unknown_boundary"]) / perimeter
    max_neighbor_contact = int(stat["max_neighbor_contact"])
    compactness = float(stat["compactness"])

    robust_open_area = (
        area >= max(3 * min_area_px, 220)
        and int(stat["thick_count"]) >= max(20, min_area_px // 4)
        and float(stat["max_distance"]) >= 5.0
    )
    small_enclosed_pocket = (
        area >= min_area_px
        and float(stat["max_distance"]) >= 3.0
        and occupied_ratio >= 0.30
        and unknown_ratio <= 0.25
        and compactness >= 0.25
        and max_neighbor_contact <= max(12, round(0.22 * perimeter))
    )
    return robust_open_area or small_enclosed_pocket


def _grow_watershed_labels(
    mask: np.ndarray, distance: np.ndarray, seed_grid: np.ndarray
) -> np.ndarray:
    import heapq

    height, width = mask.shape
    labels = np.zeros(mask.shape, dtype=np.int32)
    heap: list[tuple[float, int, int, int]] = []
    for row, col in np.argwhere(seed_grid > 0):
        label = int(seed_grid[row, col])
        labels[row, col] = label
        heapq.heappush(heap, (-float(distance[row, col]), int(row), int(col), label))

    while heap:
        _, row, col, label = heapq.heappop(heap)
        if labels[row, col] != label:
            continue
        for drow, dcol in _four_offsets():
            next_row = row + drow
            next_col = col + dcol
            if not (0 <= next_row < height and 0 <= next_col < width):
                continue
            if not mask[next_row, next_col] or labels[next_row, next_col] != 0:
                continue
            labels[next_row, next_col] = label
            heapq.heappush(
                heap,
                (
                    -float(distance[next_row, next_col]),
                    next_row,
                    next_col,
                    label,
                ),
            )
    return labels


def _frontier_mask(class_grid: np.ndarray) -> np.ndarray:
    return (class_grid == _class_code(FREE)) & np.any(
        _neighbor_values(class_grid, fill=-1) == _class_code(UNKNOWN), axis=-1
    )


def _area_boundary_mask(area_grid: np.ndarray) -> np.ndarray:
    return (area_grid > 0) & np.any(
        _neighbor_values(area_grid, fill=-1) != area_grid[..., None], axis=-1
    )


def _neighbor_values(values: np.ndarray, fill: int | bool = False) -> np.ndarray:
    """Four neighbors in the original up/down/left/right iteration order."""
    dtype = np.result_type(values.dtype, np.min_scalar_type(fill))
    padded = np.pad(values.astype(dtype, copy=False), 1, constant_values=fill)
    return np.stack(
        (padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]),
        axis=-1,
    )


def _label_geometry(
    labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[slice, ...] | None]]:
    """Accumulate area, coordinate sums and bounding boxes without per-pixel Python."""
    flat = labels.ravel()
    counts = np.bincount(flat, minlength=1)
    rows, cols = np.indices(labels.shape)
    row_sums = np.bincount(flat, weights=rows.ravel(), minlength=len(counts))
    col_sums = np.bincount(flat, weights=cols.ravel(), minlength=len(counts))
    boxes = ndi.find_objects(labels) if labels.size else []
    return counts, row_sums, col_sums, boxes


def _class_code(class_name: str) -> int:
    return _CLASS_ORDER.index(class_name)


def _four_offsets() -> tuple[tuple[int, int], ...]:
    return ((-1, 0), (1, 0), (0, -1), (0, 1))
