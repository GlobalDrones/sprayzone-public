"""Full-orthomosaic reconstruction: sliding windows, vectorization, merging and GeoJSON export.

The model is abstracted as `predict(batch_rgb) -> batch_binary_masks`, so the
pipeline runs with any predictor (the demo uses a color-index stand-in).
"""

import json
from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np
import rasterio
import rasterio.features
from rasterio.windows import Window
from PIL import Image
from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.ops import unary_union


def sliding_windows(width_px: int, height_px: int, tile_px: int, stride_px: int) -> list[Window]:
    """Windows of tile_px covering the raster with the given stride; edge windows are clipped."""
    windows = []
    y = 0
    while y < height_px:
        h = min(tile_px, height_px - y)
        x = 0
        while x < width_px:
            w = min(tile_px, width_px - x)
            windows.append(Window(col_off=x, row_off=y, width=w, height=h))
            if x + w >= width_px:
                break
            x += stride_px
        if y + h >= height_px:
            break
        y += stride_px
    return windows


def window_geometry(gsd_m: float, tile_size_m: float = 50.0, overlap: float = 0.20) -> tuple[int, int]:
    """Window size and stride in pixels for a metric window and fractional overlap."""
    tile_px = max(32, int(round(tile_size_m / gsd_m)))
    stride_px = max(16, int(round(tile_px * (1.0 - overlap))))
    return tile_px, stride_px


def resize_window(rgb: np.ndarray, net_size: int = 512) -> np.ndarray:
    """Resize an RGB window to the network input with the filter used in training.

    PIL's bilinear filter widens its support when downsampling (antialiasing). A window is
    reduced 6 to 9 times here, and cv2.INTER_LINEAR, which samples only four source pixels,
    aliases the crop rows and shifts the input away from the training tiles.
    """
    if rgb.shape[:2] == (net_size, net_size):
        return rgb
    img = Image.fromarray(np.ascontiguousarray(rgb))
    return np.asarray(img.resize((net_size, net_size), Image.Resampling.BILINEAR))


def mask_to_polygons(mask: np.ndarray, transform) -> list[Polygon]:
    """Vectorize a binary mask into polygons in the raster CRS (8-connectivity)."""
    polys = []
    for geom, val in rasterio.features.shapes(mask.astype(np.uint8), mask=mask > 0,
                                              transform=transform, connectivity=8):
        if val <= 0:
            continue
        g = shape(geom)
        if not g.is_valid:
            g = g.buffer(0)
        if g.is_valid and not g.is_empty:
            polys.append(g)
    return polys


def merge_polygons(polygons: Iterable[Polygon], simplify_tolerance_m: float = 0.1,
                   min_area_m2: float = 0.5) -> list[Polygon]:
    """Union overlapping window predictions, simplify (Douglas-Peucker) and drop small parts."""
    polygons = list(polygons)
    if not polygons:
        return []
    merged = unary_union(polygons)
    if isinstance(merged, Polygon):
        parts = [merged]
    elif isinstance(merged, MultiPolygon):
        parts = list(merged.geoms)
    else:
        parts = [g for g in getattr(merged, "geoms", []) if isinstance(g, Polygon)]

    out = []
    for p in parts:
        if simplify_tolerance_m > 0:
            p = p.simplify(simplify_tolerance_m, preserve_topology=True)
        if p.area >= min_area_m2:
            out.append(p)
    return out


def to_geojson(polygons: list[Polygon], crs_epsg: int | None, path: Path):
    features = [
        {
            "type": "Feature",
            "id": i,
            "properties": {
                "id": i,
                "area_m2": round(float(p.area), 2),
                "area_ha": round(float(p.area) / 10000.0, 4),
                "perimeter_m": round(float(p.length), 2),
            },
            "geometry": mapping(p),
        }
        for i, p in enumerate(polygons, start=1)
    ]
    fc = {"type": "FeatureCollection", "features": features}
    if crs_epsg:
        fc["crs"] = {"type": "name", "properties": {"name": f"urn:ogc:def:crs:EPSG::{crs_epsg}"}}
    Path(path).write_text(json.dumps(fc, indent=2))


def predict_orthomosaic(raster_path: Path, predict: Callable[[np.ndarray], np.ndarray],
                        net_size: int = 512, tile_size_m: float = 50.0, overlap: float = 0.20,
                        batch_size: int = 8, simplify_tolerance_m: float = 0.1,
                        min_area_m2: float = 0.5) -> tuple[list[Polygon], int | None]:
    """Run `predict` over a georeferenced RGB raster and return merged spraying-zone polygons.

    `predict` receives a (B, net_size, net_size, 3) uint8 batch and returns (B, net_size, net_size)
    binary masks. Each window is resized to net_size (see `resize_window`), predicted, resized back
    with nearest neighbor, vectorized in the raster CRS, and all windows are merged in the vector domain.
    """
    with rasterio.open(raster_path) as src:
        gsd_m = (abs(src.transform.a) + abs(src.transform.e)) / 2.0
        tile_px, stride_px = window_geometry(gsd_m, tile_size_m, overlap)
        polys: list[Polygon] = []
        batch, metas = [], []

        def flush():
            if not batch:
                return
            masks = predict(np.stack(batch))
            for m, win in zip(masks, metas):
                if not m.any():
                    continue
                w, h = int(win.width), int(win.height)
                if m.shape != (h, w):
                    m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
                polys.extend(mask_to_polygons(m, rasterio.windows.transform(win, src.transform)))
            batch.clear()
            metas.clear()

        for win in sliding_windows(src.width, src.height, tile_px, stride_px):
            rgb = np.transpose(src.read([1, 2, 3], window=win, boundless=True, fill_value=0), (1, 2, 0))
            if not rgb.any():
                continue
            batch.append(resize_window(rgb, net_size))
            metas.append(win)
            if len(batch) >= batch_size:
                flush()
        flush()
        epsg = src.crs.to_epsg() if src.crs else None

    return merge_polygons(polys, simplify_tolerance_m, min_area_m2), epsg
