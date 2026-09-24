"""End-to-end demo on synthetic data.

1. Generates synthetic 50 m x 50 m tiles (512 x 512 px) with weed polygons in YOLO format.
2. Builds the 1.5 m buffered spraying-zone targets.
3. Scores a color-index stand-in "model" with and without inference-time dilation:
   threshold calibrated on validation tiles, frozen, then applied to test tiles.
4. Runs the full-orthomosaic pipeline on a synthetic georeferenced raster and exports GeoJSON.

The stand-in predictor replaces the trained network, whose weights are not distributed;
the numbers printed here say nothing about the results reported in the paper.

    python examples/quickstart.py [--out demo_output]
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.transform import from_origin

from sprayzone import buffer, geo, labels, metrics

NET = 512
TILE_M = 50.0


def synthetic_scene(rng: np.random.Generator, h: int, w: int, n_weeds: int, weed_px: tuple[int, int]):
    """Soil-colored background with green, irregular weed patches. Returns (rgb, polygons)."""
    soil = np.array([120, 95, 70], dtype=np.float32)
    img = soil + rng.normal(0, 10, (h, w, 3)).astype(np.float32)
    img = cv2.GaussianBlur(img, (0, 0), 1.5)
    polygons = []
    for _ in range(n_weeds):
        cx, cy = rng.integers(10, w - 10), rng.integers(10, h - 10)
        r = rng.uniform(*weed_px)
        n = rng.integers(6, 11)
        ang = np.sort(rng.uniform(0, 2 * np.pi, n))
        rad = r * rng.uniform(0.5, 1.0, n)
        poly = np.stack([cx + rad * np.cos(ang), cy + rad * np.sin(ang)], 1)
        poly = np.clip(np.round(poly), 0, [w - 1, h - 1]).astype(np.int32)
        polygons.append(poly)
        green = np.array([60, 140, 50], dtype=np.float32) + rng.normal(0, 12, 3)
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [poly.reshape(-1, 1, 2)], 1)
        # partial coverage: weeds are not solid blobs at this resolution
        m &= (rng.random((h, w)) < 0.8).astype(np.uint8)
        img[m.astype(bool)] = green
    return np.clip(img, 0, 255).astype(np.uint8), polygons


def exg_probability(rgb: np.ndarray) -> np.ndarray:
    """Stand-in model: Excess Green on chromatic coordinates, mapped to [0, 1]."""
    x = rgb.astype(np.float32)
    s = x.sum(2) + 1e-6
    r, g, b = x[..., 0] / s, x[..., 1] / s, x[..., 2] / s
    exg = 2 * g - r - b
    return np.clip((cv2.GaussianBlur(exg, (0, 0), 1.0) + 0.1) / 0.6, 0, 1)


def make_split(rng, split_dir: Path, n_tiles: int):
    for sub in ("images", "labels", "masks"):
        (split_dir / sub).mkdir(parents=True, exist_ok=True)
    for i in range(n_tiles):
        n_weeds = 0 if i % 4 == 3 else int(rng.integers(5, 25))  # some negative tiles
        rgb, polys = synthetic_scene(rng, NET, NET, n_weeds, (2, 8))
        cv2.imwrite(str(split_dir / "images" / f"tile_{i:03d}.png"), rgb[..., ::-1])
        labels.write_yolo_polygons(split_dir / "labels" / f"tile_{i:03d}.txt", polys, NET)
        target = buffer.buffered_target(polys, NET, NET)
        cv2.imwrite(str(split_dir / "masks" / f"tile_{i:03d}.png"), target * 255)


def load_split(split_dir: Path, dilate_px: int):
    probs, targets, polys = [], [], []
    for img_path in sorted((split_dir / "images").glob("*.png")):
        rgb = cv2.imread(str(img_path))[..., ::-1]
        p = exg_probability(rgb)
        probs.append(buffer.dilate(p, dilate_px))
        targets.append((cv2.imread(str(split_dir / "masks" / img_path.name), 0) > 0).astype(np.uint8))
        polys.append(labels.read_yolo_polygons(split_dir / "labels" / f"{img_path.stem}.txt", NET))
    return probs, targets, polys


def tile_demo(out: Path, rng):
    make_split(rng, out / "tiles" / "valid", 8)
    make_split(rng, out / "tiles" / "test", 8)
    radius_px = buffer.radius_to_px(buffer.BUFFER_RADIUS_M, buffer.tile_gsd_m(NET, TILE_M))
    print(f"Buffer: 1.5 m at {buffer.tile_gsd_m(NET) * 100:.2f} cm/px -> radius {radius_px} px")

    rows = []
    for name, d in (("no dilation", 0), ("inference-time dilation", radius_px)):
        val = load_split(out / "tiles" / "valid", d)
        t = metrics.select_threshold(val[0], val[1])
        m = metrics.evaluate(*load_split(out / "tiles" / "test", d), threshold=t)
        rows.append((name, m))

    keys = ["pred_threshold", "TR@25", "TR@50", "TR@60", "TR@75", "TR@90",
            "dice_micro", "fp_ratio", "fn_ratio", "n_polygons"]
    print(f"\n{'metric':<16}" + "".join(f"{n:>26}" for n, _ in rows))
    for k in keys:
        print(f"{k:<16}" + "".join(f"{m[k]:>26.4f}" if isinstance(m[k], float) else f"{m[k]:>26}"
                                   for _, m in rows))


def ortho_demo(out: Path, rng):
    gsd = 0.02  # 2 cm/px; the raster uses a local frame with an arbitrary origin and no CRS
    h, w = 4000, 6000  # 80 m x 120 m
    rgb, _ = synthetic_scene(rng, h, w, n_weeds=120, weed_px=(10, 40))
    ortho = out / "synthetic_ortho.tif"
    with rasterio.open(ortho, "w", driver="GTiff", height=h, width=w, count=3, dtype="uint8",
                       transform=from_origin(0.0, h * gsd, gsd, gsd)) as dst:
        dst.write(np.transpose(rgb, (2, 0, 1)))

    radius_px = buffer.radius_to_px(buffer.BUFFER_RADIUS_M, buffer.tile_gsd_m(NET, TILE_M))

    def predict(batch):
        return np.stack([buffer.dilate((exg_probability(x) > 0.5).astype(np.uint8), radius_px)
                         for x in batch])

    polys, epsg = geo.predict_orthomosaic(ortho, predict, net_size=NET)
    geo.to_geojson(polys, epsg, out / "spraying_zones.geojson")
    area = sum(p.area for p in polys)
    print(f"\nOrthomosaic: {w}x{h} px, {w * gsd:.0f} m x {h * gsd:.0f} m")
    print(f"Spraying zones: {len(polys)} polygons, {area:.1f} m2 "
          f"({100 * area / (w * h * gsd * gsd):.1f}% of the field)")
    print(f"GeoJSON written to {out / 'spraying_zones.geojson'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("demo_output"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    tile_demo(args.out, rng)
    ortho_demo(args.out, rng)


if __name__ == "__main__":
    main()
