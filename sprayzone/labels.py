"""Reading polygon annotations in the YOLO segmentation text format."""

from pathlib import Path

import numpy as np


def _normalized_polygons(label_path: Path) -> list[np.ndarray]:
    """Each line is `class x1 y1 x2 y2 ...` with coordinates normalized to [0, 1]."""
    polygons = []
    for line in Path(label_path).read_text().splitlines():
        parts = line.split()
        if len(parts) < 7:
            continue
        polygons.append(np.array([float(v) for v in parts[1:]]).reshape(-1, 2))
    return polygons


def read_yolo_polygons(label_path: Path, size: int) -> list[np.ndarray]:
    """Polygons for evaluation, as (N, 2) int arrays in a size x size frame.

    Coordinates are scaled by (size - 1) and rounded, as in the evaluation at 512 x 512 px.
    """
    return [np.round(xy * (size - 1)).astype(np.int32) for xy in _normalized_polygons(label_path)]


def read_yolo_polygons_for_mask(label_path: Path, width: int, height: int) -> list[np.ndarray]:
    """Polygons for target-mask generation at the exported tile resolution.

    Coordinates are scaled by the image size and truncated, as in the mask generation.
    """
    return [(xy * [width, height]).astype(np.int32) for xy in _normalized_polygons(label_path)]


def write_yolo_polygons(label_path: Path, polygons: list[np.ndarray], size: int, cls: int = 0):
    lines = []
    for poly in polygons:
        xy = np.asarray(poly, dtype=float) / (size - 1)
        lines.append(" ".join([str(cls)] + [f"{v:.6f}" for v in xy.ravel()]))
    Path(label_path).write_text("\n".join(lines) + "\n")
