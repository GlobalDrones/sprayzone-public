"""Grid de predições de teste para modelos YOLO, no mesmo estilo visual e de
métricas do `train/plots.py::save_test_predictions_grid` (GT em azul,
predição em verde, polígonos-alvo em vermelho + card de métricas)."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from train.plots import draw_polygons
from train_yolo.eval_utils import MAX_DET, EvalSplit, _mask_to_prob


def _apply_overlay(img_float, mask, color_rgb, alpha=0.45):
    mask_bool = mask > 0.5
    overlay = img_float.copy()
    for c in range(3):
        overlay[..., c] = np.where(mask_bool, img_float[..., c] * (1 - alpha) + color_rgb[c] * alpha, img_float[..., c])
    return np.clip(overlay, 0, 1)


def save_test_predictions_grid_yolo(model, split_data: EvalSplit, device, output_path: Path,
                                     pred_threshold: float, test_metrics: dict, best_epoch: int,
                                     num_samples: int = 9, alpha: float = 0.45):
    import cv2

    n = min(num_samples, len(split_data))
    samples = []
    for i in range(n):
        img_bgr = cv2.imread(str(split_data.img_paths[i]), cv2.IMREAD_COLOR)
        img_bgr = cv2.resize(img_bgr, (split_data.img_size, split_data.img_size))
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        gt_mask = split_data.load_gt_mask(i)
        polys = split_data.polys[i]
        samples.append((img_rgb, gt_mask, polys))

    results = model.predict(
        [str(split_data.img_paths[i]) for i in range(n)],
        imgsz=split_data.img_size, device=device, conf=0.05, iou=0.6, max_det=MAX_DET, verbose=False,
    )
    probs = [_mask_to_prob(res, split_data.img_size) for res in results]

    BLUE = np.array([0.0, 0.4, 1.0])
    GREEN = np.array([0.0, 1.0, 0.2])

    fig = plt.figure(figsize=(20, 13.5), facecolor='white')
    gs = fig.add_gridspec(
        4, 3, height_ratios=[1.0, 1.0, 1.0, 0.38],
        hspace=0.22, wspace=0.08, left=0.03, right=0.97, top=0.93, bottom=0.03,
    )

    for idx in range(9):
        row, col = idx // 3, idx % 3
        ax = fig.add_subplot(gs[row, col])
        if idx < n:
            img_rgb, gt_mask, polys = samples[idx]
            pred_mask = (probs[idx] > pred_threshold).astype(np.float32)

            gt_overlay = _apply_overlay(img_rgb, gt_mask, BLUE, alpha)
            pred_overlay = _apply_overlay(img_rgb, pred_mask, GREEN, alpha)
            gt_overlay = draw_polygons(gt_overlay, polys)
            pred_overlay = draw_polygons(pred_overlay, polys)

            separator = np.ones((gt_overlay.shape[0], 4, 3))
            side_by_side = np.concatenate([gt_overlay, separator, pred_overlay], axis=1)

            ax.imshow(side_by_side)
            ax.set_title(
                f"Sample #{idx + 1}   [ Left: Ground Truth  |  Right: Prediction ]",
                fontsize=10, fontweight="bold", color="#1e293b", pad=5,
            )
        ax.axis("off")

    fig.suptitle(
        "Test Set Evaluation — Ground Truth (Blue) vs Model Prediction (Green) | Target Polygons (Red)",
        fontsize=14.5, fontweight="bold", color="#0f172a", y=0.975,
    )

    card_ax = fig.add_subplot(gs[3, :])
    card_ax.set_facecolor("#f8fafc")
    for spine in card_ax.spines.values():
        spine.set_color("#cbd5e1")
        spine.set_linewidth(1.2)
    card_ax.set_xticks([])
    card_ax.set_yticks([])

    cov25 = test_metrics['target_recall_cov25'] * 100
    cov50 = test_metrics['target_recall_cov50'] * 100
    cov60 = test_metrics['target_recall_cov60'] * 100
    cov75 = test_metrics['target_recall_cov75'] * 100
    cov90 = test_metrics['target_recall_cov90'] * 100
    empty_rate = test_metrics['negative_tile_empty_rate'] * 100
    fp_rate = test_metrics['negative_tile_fp_rate'] * 100

    card_ax.text(
        0.02, 0.86,
        f"PERFORMANCE SUMMARY  •  Best Checkpoint: Epoch {best_epoch}  |  Optimal Threshold: {pred_threshold:.2f}  |  Test Loss: {test_metrics.get('loss', 0.0):.4f}",
        fontsize=10, fontweight="bold", color="#0f172a", va="center",
    )
    card_ax.axhline(0.74, color="#e2e8f0", linewidth=1.0, xmin=0.01, xmax=0.99)

    col1_text = (
        "PIXEL-LEVEL PERFORMANCE\n"
        f"  • Dice (Micro):  {test_metrics['dice_micro']:.4f}\n"
        f"  • IoU (Micro):   {test_metrics['iou_micro']:.4f}\n"
        f"  • Precision:     {test_metrics['precision']:.4f}\n"
        f"  • Recall:        {test_metrics['recall']:.4f}"
    )
    card_ax.text(0.03, 0.38, col1_text, fontsize=8.5, family="sans-serif", color="#334155", va="center", linespacing=1.4)

    col2_text = (
        "GLOBAL STATS & MACRO\n"
        f"  • F1 Score:      {test_metrics['f1_score']:.4f}\n"
        f"  • Accuracy:      {test_metrics['accuracy']:.4f}\n"
        f"  • Specificity:   {test_metrics['specificity']:.4f}\n"
        f"  • Dice (Macro):  {test_metrics['dice_macro']:.4f}"
    )
    card_ax.text(0.27, 0.38, col2_text, fontsize=8.5, family="sans-serif", color="#334155", va="center", linespacing=1.4)

    col3_text = (
        "TARGET RECALL (POLYGONS)\n"
        f"  • Cov ≥ 25%:   {cov25:>6.2f}%\n"
        f"  • Cov ≥ 50%:   {cov50:>6.2f}%\n"
        f"  • Cov ≥ 60%:   {cov60:>6.2f}% [Criterion]\n"
        f"  • Cov ≥ 75%:   {cov75:>6.2f}%   (Cov ≥ 90%: {cov90:.2f}%)"
    )
    card_ax.text(0.51, 0.38, col3_text, fontsize=8.5, family="sans-serif", color="#334155", va="center", linespacing=1.4)

    col4_text = (
        "TILE BREAKDOWN\n"
        f"  • Positive Recall: {test_metrics['positive_tile_recall_mean']:.4f} ± {test_metrics['positive_tile_recall_std']:.4f} (P10: {test_metrics['positive_tile_recall_p10']:.4f})\n"
        f"  • Positive Dice:   {test_metrics['positive_tile_dice_mean']:.4f} ± {test_metrics['positive_tile_dice_std']:.4f} (P10: {test_metrics['positive_tile_dice_p10']:.4f})\n"
        f"  • Clean Tiles (Empty Rate): {empty_rate:.2f}%\n"
        f"  • False Positive Tiles:     {fp_rate:.2f}%"
    )
    card_ax.text(0.75, 0.38, col4_text, fontsize=8.5, family="sans-serif", color="#334155", va="center", linespacing=1.4)

    fig.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"Grid de teste salvo em: {output_path}")
