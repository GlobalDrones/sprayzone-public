"""Evaluation metrics: Target Recall at coverage k (TR@k) and pixel/tile metrics.

TR@k is always computed against the original, non-dilated weed polygons G_i,
whatever the target the model was trained on:

    C_i  = |G_i ∩ P| / |G_i|
    TR@k = (1/N) * sum_i 1[C_i >= k]

Pixel metrics are micro-averaged (global TP/FP/FN/TN over all tiles of a
split); Dice/IoU Macro are the mean of per-tile values.

The area measures (Area, Waste, Missed) use one reference for every condition:
the ring of 1.5 m around the original annotations.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

COVERAGE_THRESHOLDS = (0.25, 0.50, 0.60, 0.75, 0.90)
THRESHOLD_CANDIDATES = tuple(
    [round(float(t), 2) for t in np.arange(0.02, 0.095, 0.01)]
    + [round(float(t), 2) for t in np.arange(0.10, 0.91, 0.05)]
)  # 0.02 to 0.09 in steps of 0.01, then 0.10 to 0.90 in steps of 0.05
EPS = 1e-6


def polygon_coverages(pred_mask: np.ndarray, polygons: list[np.ndarray]) -> np.ndarray:
    """Fractional coverage C_i of each polygon by a binary prediction.

    polygons are (N, 2) integer pixel coordinates in the frame of pred_mask.
    Polygons that rasterize to zero pixels are skipped, as in the original code.
    """
    pred = pred_mask.astype(bool)
    coverages = []
    for poly in polygons:
        g = np.zeros(pred.shape, dtype=np.uint8)
        cv2.fillPoly(g, [np.asarray(poly, dtype=np.int32).reshape(-1, 1, 2)], 1)
        area = int(g.sum())
        if area == 0:
            continue
        coverages.append(np.logical_and(pred, g).sum() / area)
    return np.asarray(coverages, dtype=float)


def target_recall(coverages: np.ndarray, k: float) -> float:
    """TR@k from pooled polygon coverages."""
    return float(np.mean(coverages >= k)) if len(coverages) else 0.0


@dataclass
class Accumulator:
    """Accumulates counts over the tiles of one split at a fixed threshold."""

    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0
    tile_dice: list = field(default_factory=list)
    tile_iou: list = field(default_factory=list)
    pos_tile_recall: list = field(default_factory=list)
    pos_tile_dice: list = field(default_factory=list)
    neg_tiles_total: int = 0
    neg_tiles_with_fp: int = 0
    coverages: list = field(default_factory=list)

    def add(self, pred: np.ndarray, target: np.ndarray, polygons: list[np.ndarray]):
        """pred and target are binary masks of one tile; polygons are its original annotations."""
        p = pred.astype(bool)
        t = target.astype(bool)
        tp = int(np.sum(p & t))
        fp = int(np.sum(p & ~t))
        fn = int(np.sum(~p & t))
        tn = int(np.sum(~p & ~t))
        self.tp += tp
        self.fp += fp
        self.fn += fn
        self.tn += tn

        dice = (2 * tp + EPS) / (2 * tp + fp + fn + EPS)
        self.tile_dice.append(dice)
        self.tile_iou.append((tp + EPS) / (tp + fp + fn + EPS))

        if t.any():
            self.pos_tile_recall.append(tp / (tp + fn) if (tp + fn) else 0.0)
            self.pos_tile_dice.append(dice)
        else:
            self.neg_tiles_total += 1
            if p.any():
                self.neg_tiles_with_fp += 1

        self.coverages.extend(polygon_coverages(p, polygons))

    @property
    def dice_micro(self) -> float:
        d = 2 * self.tp + self.fp + self.fn
        return 2 * self.tp / d if d else 0.0

    def metrics(self) -> dict:
        tp, fp, fn, tn = self.tp, self.fp, self.fn, self.tn
        total = tp + fp + fn + tn
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        pos_recall = np.array(self.pos_tile_recall or [0.0])
        pos_dice = np.array(self.pos_tile_dice or [0.0])
        neg = self.neg_tiles_total
        cov = np.asarray(self.coverages)

        out = {
            "precision": precision,
            "recall": recall,
            "f1_score": 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0,
            "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
            "accuracy": (tp + tn) / total if total else 0.0,
            "fp_ratio": fp / (tp + fp) if (tp + fp) else 0.0,
            "fn_ratio": fn / (tp + fn) if (tp + fn) else 0.0,
            "dice_micro": self.dice_micro,
            "iou_micro": tp / (tp + fp + fn) if (tp + fp + fn) else 0.0,
            "dice_macro": float(np.mean(self.tile_dice)) if self.tile_dice else 0.0,
            "iou_macro": float(np.mean(self.tile_iou)) if self.tile_iou else 0.0,
            "positive_tile_recall_mean": float(np.mean(pos_recall)),
            "positive_tile_recall_std": float(np.std(pos_recall)),
            "positive_tile_recall_p10": float(np.percentile(pos_recall, 10)),
            "positive_tile_dice_mean": float(np.mean(pos_dice)),
            "positive_tile_dice_std": float(np.std(pos_dice)),
            "positive_tile_dice_p10": float(np.percentile(pos_dice, 10)),
            "negative_tile_empty_rate": (neg - self.neg_tiles_with_fp) / neg if neg else 0.0,
            "negative_tile_fp_rate": self.neg_tiles_with_fp / neg if neg else 0.0,
            "n_polygons": len(cov),
        }
        for k in COVERAGE_THRESHOLDS:
            out[f"TR@{round(k * 100)}"] = target_recall(cov, k)
        return out


def select_threshold(probs: list[np.ndarray], targets: list[np.ndarray],
                     candidates=THRESHOLD_CANDIDATES) -> float:
    """Validation threshold maximizing Dice Micro; ties go to the higher threshold."""
    best_t, best_key = candidates[0], (-1.0, -1.0)
    for t in candidates:
        acc = Accumulator()
        for p, g in zip(probs, targets):
            acc.add(p > t, g, [])
        key = (acc.dice_micro, t)
        if key > best_key:
            best_t, best_key = t, key
    return best_t


def evaluate(probs: list[np.ndarray], targets: list[np.ndarray],
             polygons: list[list[np.ndarray]], threshold: float) -> dict:
    """All metrics of a split at a frozen threshold."""
    acc = Accumulator()
    for p, g, polys in zip(probs, targets, polygons):
        acc.add(p > threshold, g, polys)
    return {"pred_threshold": threshold, **acc.metrics()}


def imaged_pixels(rgb: np.ndarray, min_sum: int = 15) -> np.ndarray:
    """Pixels with image content (R + G + B > min_sum); orthomosaic nodata borders are excluded."""
    return rgb.astype(np.int32).sum(axis=2) > min_sum


def area_metrics(preds: list[np.ndarray], weeds: list[np.ndarray], rings: list[np.ndarray],
                 valids: list[np.ndarray]) -> dict:
    """Area, Waste and Missed over the tiles of a split, in percent.

    preds, weeds (original annotation), rings (annotation dilated by 1.5 m) and valids
    (imaged pixels) are binary masks of the same size, one per tile.

      area    predicted area / imaged area
      waste   predicted area outside the ring / imaged area
      missed  annotated weed area not covered by the prediction / annotated weed area
    """
    n_valid = n_pred = n_waste = n_weed = n_missed = 0
    for p, w, r, v in zip(preds, weeds, rings, valids, strict=True):
        p, w, r, v = (m.astype(bool) for m in (p, w, r, v))
        n_valid += int(v.sum())
        n_pred += int((p & v).sum())
        n_waste += int((p & v & ~r).sum())
        n_weed += int(w.sum())
        n_missed += int((w & ~p).sum())
    return {
        "area_pct": 100 * n_pred / n_valid if n_valid else 0.0,
        "waste_pct": 100 * n_waste / n_valid if n_valid else 0.0,
        "missed_pct": 100 * n_missed / n_weed if n_weed else 0.0,
    }
