"""Operational buffer: dilation of weed masks by a metric margin.

The same routine builds the buffered training targets (dilation of the
annotated weed mask) and the inference-time dilation of predictions.
"""

import cv2
import numpy as np

TILE_SIZE_M = 50.0
BUFFER_RADIUS_M = 1.5


def tile_gsd_m(width_px: int, tile_size_m: float = TILE_SIZE_M) -> float:
    """Effective ground sampling distance (m/px) of a tile whose 50 m side is width_px wide.

    For tiles truncated at the orthomosaic border, pass the longer side.
    """
    return tile_size_m / width_px


def radius_to_px(radius_m: float, gsd_m: float) -> int:
    """Convert a metric radius to pixels, truncating as in the original experiments."""
    return int(radius_m / gsd_m)


def elliptical_kernel(radius_px: int) -> np.ndarray:
    size = 2 * radius_px + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def dilate(mask: np.ndarray, radius_px: int) -> np.ndarray:
    """Dilate a binary mask (or probability map) with a circular element.

    dilate(union(G_i)) equals union(dilate(G_i)), so overlapping buffers merge
    into a single spraying zone. On a probability map, dilation is a local max,
    and thresholding commutes with it: dilate(p) > t == dilate(p > t).
    """
    if radius_px <= 0:
        return mask.copy()
    return cv2.dilate(mask, elliptical_kernel(radius_px), iterations=1)


def rasterize_polygons(polygons: list[np.ndarray], height: int, width: int) -> np.ndarray:
    """Fill a list of (N, 2) integer pixel-coordinate polygons into a uint8 {0, 1} mask."""
    mask = np.zeros((height, width), dtype=np.uint8)
    for poly in polygons:
        cv2.fillPoly(mask, [np.asarray(poly, dtype=np.int32).reshape(-1, 1, 2)], 1)
    return mask


def buffered_target(polygons: list[np.ndarray], height: int, width: int,
                    radius_m: float = BUFFER_RADIUS_M,
                    tile_size_m: float = TILE_SIZE_M) -> np.ndarray:
    """Spraying-zone target: union of annotated polygons dilated by radius_m."""
    radius_px = radius_to_px(radius_m, tile_gsd_m(max(height, width), tile_size_m))
    return dilate(rasterize_polygons(polygons, height, width), radius_px)
