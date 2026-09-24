"""Evaluate predictions on a folder of tiles with YOLO polygon labels (e.g. sample_tiles/).

Follows the evaluation of the paper: the 1.5 m buffered target is built at the exported
tile resolution (50 m tile), resized to 512 x 512 with nearest neighbor, and TR@k is computed
against the original, non-dilated polygons in the 512 x 512 frame.

Predictions are read from --pred-dir (grayscale images with the tile's stem, values in [0, 255]
read as probabilities, or binary masks). Without --pred-dir, the Excess Green stand-in from
quickstart.py is used. With a single folder there is no validation split, so the threshold is
fixed by --threshold instead of calibrated.

    python examples/evaluate_tiles.py --tiles sample_tiles [--pred-dir my_preds] [--dilate]
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from sprayzone import buffer, labels, metrics
from quickstart import exg_probability

NET = 512


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", type=Path, default=Path("sample_tiles"))
    ap.add_argument("--pred-dir", type=Path, default=None)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--dilate", action="store_true", help="apply the 1.5 m inference-time dilation")
    args = ap.parse_args()

    radius_px = buffer.radius_to_px(buffer.BUFFER_RADIUS_M, buffer.tile_gsd_m(NET))
    probs, targets, polys = [], [], []
    for img_path in sorted((args.tiles / "images").iterdir()):
        label_path = args.tiles / "labels" / f"{img_path.stem}.txt"
        bgr = cv2.imread(str(img_path))
        h, w = bgr.shape[:2]

        target = buffer.buffered_target(labels.read_yolo_polygons_for_mask(label_path, w, h), h, w)
        targets.append(cv2.resize(target, (NET, NET), interpolation=cv2.INTER_NEAREST))
        polys.append(labels.read_yolo_polygons(label_path, NET))

        if args.pred_dir:
            pred_path = next(args.pred_dir.glob(f"{img_path.stem}.*"))
            p = cv2.imread(str(pred_path), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
            p = cv2.resize(p, (NET, NET), interpolation=cv2.INTER_LINEAR)
        else:
            p = exg_probability(cv2.resize(bgr, (NET, NET), interpolation=cv2.INTER_LINEAR)[..., ::-1])
        probs.append(buffer.dilate(p, radius_px) if args.dilate else p)

    m = metrics.evaluate(probs, targets, polys, args.threshold)
    print(f"{len(probs)} tiles, {m['n_polygons']} weed polygons, threshold {args.threshold}"
          f"{', inference-time dilation' if args.dilate else ''}")
    for k in ("TR@25", "TR@50", "TR@60", "TR@75", "TR@90", "dice_micro", "precision",
              "recall", "fp_ratio", "fn_ratio", "negative_tile_fp_rate"):
        print(f"  {k:<22}{m[k]:.4f}")


if __name__ == "__main__":
    main()
