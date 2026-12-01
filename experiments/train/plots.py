import csv
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

from train.dataset import decompact_poly_fom_np


# =========================================================================
# 1. FUNÇÃO PARA PLOTAR MÉTRICAS A CADA ÉPOCA — Grid 5×6, 26 painéis
# =========================================================================
def save_training_plots(csv_path: Path, output_path: Path, encoder: str):
    """Lê o histórico do CSV e gera os gráficos de treino vs validação."""
    if not csv_path.exists():
        return

    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return

    epochs = [int(row["epoch"]) for row in rows]

    # Determinar best epoch: maior val_target_recall_cov60, desempate por val_precision
    best_epoch = epochs[0]
    best_key = (-1.0, -1.0)
    for row in rows:
        rc60 = float(row.get('val_target_recall_cov60', 0))
        prec = float(row.get('val_precision', 0))
        key = (rc60, prec)
        if key > best_key:
            best_key = key
            best_epoch = int(row['epoch'])

    # Definição dos 26 painéis na ordem especificada
    # Tupla: (csv_suffix, título, só_val)
    panels = [
        ('loss', 'Loss', False),
        ('best_pred_threshold', 'Best Prediction Threshold', True),
        ('dice_macro', 'Dice Macro', False),
        ('dice_micro', 'Dice Micro', False),
        ('iou_macro', 'IoU Macro', False),
        ('iou_micro', 'IoU Micro', False),
        ('target_recall_cov25', 'Target Recall — Coverage ≥ 25%', False),
        ('target_recall_cov50', 'Target Recall — Coverage ≥ 50%', False),
        ('target_recall_cov60', 'Target Recall — Coverage ≥ 60%', False),
        ('target_recall_cov75', 'Target Recall — Coverage ≥ 75%', False),
        ('target_recall_cov90', 'Target Recall — Coverage ≥ 90%', False),
        ('precision', 'Precision', False),
        ('recall', 'Recall', False),
        ('fp_ratio', 'FP Ratio — FP / (TP + FP)', False),
        ('fn_ratio', 'FN Ratio — FN / (TP + FN)', False),
        ('f1_score', 'F1 Pixel', False),
        ('positive_tile_recall_mean', 'Positive Tile Recall Mean', False),
        ('positive_tile_recall_std', 'Positive Tile Recall Std', False),
        ('positive_tile_recall_p10', 'Positive Tile Recall P10', False),
        ('positive_tile_dice_mean', 'Positive Tile Dice Mean', False),
        ('positive_tile_dice_std', 'Positive Tile Dice Std', False),
        ('positive_tile_dice_p10', 'Positive Tile Dice P10', False),
        ('negative_tile_empty_rate', 'Negative Tile Empty Rate', False),
        ('negative_tile_fp_rate', 'Negative Tile FP Rate', False),
        ('specificity', 'Specificity', False),
        ('accuracy', 'Accuracy', False),
    ]

    fig, axes = plt.subplots(5, 6, figsize=(28, 20))
    axes = axes.flatten()

    for idx, (metric_key, title, val_only) in enumerate(panels):
        ax = axes[idx]

        if metric_key == 'best_pred_threshold':
            # Coluna própria no CSV (não tem prefixo train_/val_)
            col = 'best_pred_threshold'
            if col in rows[0]:
                vals = [float(row[col]) for row in rows]
                ax.plot(epochs, vals, label='Val', color='tab:orange', marker='.')
                ax.axvline(x=best_epoch, color='tab:red', linestyle='--', alpha=0.7, label=f'Best (ep {best_epoch})')
        else:
            train_key = f"train_{metric_key}"
            val_key = f"val_{metric_key}"
            if not val_only and train_key in rows[0]:
                ax.plot(epochs, [float(row[train_key]) for row in rows],
                        label="Train", color="tab:blue", marker=".")
            if val_key in rows[0]:
                ax.plot(epochs, [float(row[val_key]) for row in rows],
                        label="Val", color="tab:orange", marker=".")
            ax.axvline(x=best_epoch, color='tab:red', linestyle='--', alpha=0.7, label=f'Best (ep {best_epoch})')

        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Época", fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(fontsize=7)

    # Desliga células vazias
    for ax in axes[len(panels):]:
        ax.axis("off")

    fig.suptitle(
        f"Métricas de treino e validação — Encoder: {encoder}\n"
        f"Best epoch criterion: max val_target_recall_cov60, tiebreak by val_precision",
        fontsize=14, fontweight="bold",
    )
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


# =========================================================================
# 2. FUNÇÃO PARA GERAR O GRID DE TESTE (GT EM AZUL / PRED EM VERDE)
# =========================================================================
def draw_polygons(image, compact_polys, color=(1.0, 0.0, 0.0), thickness=2):
    """Desenha os polígonos compactados, já em pixels, sobre uma imagem RGB."""
    output = image.copy()
    for polygon in decompact_poly_fom_np(compact_polys):
        points = np.asarray(polygon.points, dtype=np.int32).reshape(-1, 1, 2)
        if len(points) >= 2:
            cv2.polylines(output, [points], True, color, thickness, cv2.LINE_AA)
    return output


def save_test_predictions_grid(model, test_loader, device, output_path: Path,
                                pred_threshold, test_metrics, best_epoch,
                                num_samples: int = 9, alpha: float = 0.45):
    """
    Generates a high-quality 3x3 grid of test predictions with a clean executive summary card.
    Each grid cell:
      - Left:  Original image + Ground Truth Mask (Blue) + Target Polygons (Red)
      - Right: Original image + Predicted Mask (Green) + Target Polygons (Red)
    """
    model.eval()
    samples = []

    with torch.no_grad():
        for imgs, masks, polys in test_loader:
            imgs_dev = imgs.to(device)
            preds = model(imgs_dev)

            # Mask binarization with calibrated threshold
            if preds.shape[1] == 1:
                preds_bin = (torch.sigmoid(preds) > pred_threshold).squeeze(1).cpu().numpy()
            else:
                preds_bin = torch.argmax(preds, dim=1).cpu().numpy()

            imgs_np = imgs.permute(0, 2, 3, 1).cpu().numpy()
            masks_np = masks.squeeze(1).cpu().numpy() if masks.ndim == 4 else masks.cpu().numpy()

            for i in range(len(imgs_np)):
                samples.append((imgs_np[i], masks_np[i], preds_bin[i], polys[i]))
                if len(samples) >= num_samples:
                    break
            if len(samples) >= num_samples:
                break

    if not samples:
        print("Warning: No images found in test loader.")
        return

    # Overlay helper
    def apply_overlay(img, mask, color_rgb):
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img_norm = np.clip(img * std + mean, 0, 1)
        if img_norm.shape[-1] == 1:
            img_norm = np.repeat(img_norm, 3, axis=-1)

        overlay = img_norm.copy()
        mask_bool = mask > 0.5
        for c in range(3):
            overlay[..., c] = np.where(
                mask_bool,
                img_norm[..., c] * (1 - alpha) + color_rgb[c] * alpha,
                img_norm[..., c]
            )
        return np.clip(overlay, 0, 1)

    BLUE = np.array([0.0, 0.4, 1.0])   # Ground Truth
    GREEN = np.array([0.0, 1.0, 0.2])  # Prediction

    # Create figure with GridSpec: 3 rows for images + 1 row for metrics card
    fig = plt.figure(figsize=(20, 13.5), facecolor='white')
    gs = fig.add_gridspec(
        4, 3,
        height_ratios=[1.0, 1.0, 1.0, 0.38],
        hspace=0.22, wspace=0.08,
        left=0.03, right=0.97, top=0.93, bottom=0.03
    )

    # Plot 3x3 images
    for idx in range(num_samples):
        row = idx // 3
        col = idx % 3
        ax = fig.add_subplot(gs[row, col])

        if idx < len(samples):
            img, gt_mask, pred_mask, polys = samples[idx]

            gt_overlay = apply_overlay(img, gt_mask, BLUE)
            pred_overlay = apply_overlay(img, pred_mask, GREEN)
            gt_overlay = draw_polygons(gt_overlay, polys)
            pred_overlay = draw_polygons(pred_overlay, polys)

            # Side-by-side: Left (GT Blue) | Divider (White) | Right (Pred Green)
            separator = np.ones((gt_overlay.shape[0], 4, 3))
            side_by_side = np.concatenate([gt_overlay, separator, pred_overlay], axis=1)

            ax.imshow(side_by_side)
            ax.set_title(
                f"Sample #{idx + 1}   [ Left: Ground Truth  |  Right: Prediction ]",
                fontsize=10,
                fontweight="bold",
                color="#1e293b",
                pad=5,
            )
        ax.axis("off")

    # Overall title
    fig.suptitle(
        "Test Set Evaluation — Ground Truth (Blue) vs Model Prediction (Green) | Target Polygons (Red)",
        fontsize=14.5,
        fontweight="bold",
        color="#0f172a",
        y=0.975,
    )

    # Metrics Summary Card spanning all 3 columns at the bottom
    card_ax = fig.add_subplot(gs[3, :])
    card_ax.set_facecolor("#f8fafc")
    for spine in card_ax.spines.values():
        spine.set_color("#cbd5e1")
        spine.set_linewidth(1.2)
    card_ax.set_xticks([])
    card_ax.set_yticks([])

    # Metrics data formatting
    cov25 = test_metrics['target_recall_cov25'] * 100
    cov50 = test_metrics['target_recall_cov50'] * 100
    cov60 = test_metrics['target_recall_cov60'] * 100
    cov75 = test_metrics['target_recall_cov75'] * 100
    cov90 = test_metrics['target_recall_cov90'] * 100
    empty_rate = test_metrics['negative_tile_empty_rate'] * 100
    fp_rate = test_metrics['negative_tile_fp_rate'] * 100

    # Header bar inside card
    card_ax.text(
        0.02, 0.86,
        f"PERFORMANCE SUMMARY  •  Best Checkpoint: Epoch {best_epoch}  |  Optimal Threshold: {pred_threshold:.2f}  |  Test Loss: {test_metrics['loss']:.4f}",
        fontsize=10, fontweight="bold", color="#0f172a", va="center"
    )

    # Divider line
    card_ax.axhline(0.74, color="#e2e8f0", linewidth=1.0, xmin=0.01, xmax=0.99)

    # 4 Columns of information
    # Column 1: Core Pixel Metrics
    col1_text = (
        "PIXEL-LEVEL PERFORMANCE\n"
        f"  • Dice (Micro):  {test_metrics['dice_micro']:.4f}\n"
        f"  • IoU (Micro):   {test_metrics['iou_micro']:.4f}\n"
        f"  • Precision:     {test_metrics['precision']:.4f}\n"
        f"  • Recall:        {test_metrics['recall']:.4f}"
    )
    card_ax.text(0.03, 0.38, col1_text, fontsize=8.5, family="sans-serif", color="#334155", va="center", linespacing=1.4)

    # Column 2: Additional Metrics
    col2_text = (
        "GLOBAL STATS & MACRO\n"
        f"  • F1 Score:      {test_metrics['f1_score']:.4f}\n"
        f"  • Accuracy:      {test_metrics['accuracy']:.4f}\n"
        f"  • Specificity:   {test_metrics['specificity']:.4f}\n"
        f"  • Dice (Macro):  {test_metrics['dice_macro']:.4f}"
    )
    card_ax.text(0.27, 0.38, col2_text, fontsize=8.5, family="sans-serif", color="#334155", va="center", linespacing=1.4)

    # Column 3: Target Recall (Polygons)
    col3_text = (
        "TARGET RECALL (POLYGONS)\n"
        f"  • Cov ≥ 25%:   {cov25:>6.2f}%\n"
        f"  • Cov ≥ 50%:   {cov50:>6.2f}%\n"
        f"  • Cov ≥ 60%:   {cov60:>6.2f}% [Criterion]\n"
        f"  • Cov ≥ 75%:   {cov75:>6.2f}%   (Cov ≥ 90%: {cov90:.2f}%)"
    )
    card_ax.text(0.51, 0.38, col3_text, fontsize=8.5, family="sans-serif", color="#334155", va="center", linespacing=1.4)

    # Column 4: Tile Distribution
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
