import cv2
import numpy as np
import torch
from train.dataset import decompact_poly_fom_np

THRESHOLD_CANDIDATES = (
    [round(t, 2) for t in np.arange(0.02, 0.095, 0.01)]
    + [round(t, 2) for t in np.arange(0.10, 0.91, 0.05)]
)
# [0.02, 0.03, ..., 0.09] + [0.10, 0.15, ..., 0.90] — 25 candidatos.
# A versão submetida começava em 0.10, e a ResNet-34 sem buffer escolheu
# exatamente a borda (revisão COMPAG, R2.10); a grade foi estendida para baixo.

COVERAGE_THRESHOLDS = [0.25, 0.50, 0.60, 0.75, 0.90]


def init_accumulator(threshold_candidates):
    return {
        t: {
            # Pixel-level absolutos (para métricas micro)
            'tp': 0, 'fp': 0, 'fn': 0, 'tn': 0,
            # Por tile (para métricas macro e percentis)
            'tile_dice': [],        # todos os tiles (positivos e negativos)
            'tile_iou': [],
            'pos_tile_recall': [],  # apenas tiles onde GT tem pixels positivos
            'pos_tile_dice': [],
            # Tiles negativos (GT sem nenhum pixel positivo)
            'neg_tiles_total': 0,
            'neg_tiles_with_fp': 0,
            # Cobertura de polígonos
            'polys_total': 0,
            'polys_cov25': 0, 'polys_cov50': 0,
            'polys_cov60': 0, 'polys_cov75': 0,
            'polys_cov90': 0,
        }
        for t in threshold_candidates
    }


def accumulate_batch(preds_logits, masks, polys_batch, accumulator, threshold_candidates):
    """Acumula métricas por batch para todos os thresholds candidatos.

    preds_logits: tensor (B, 1, H, W) logits.
    masks: tensor (B, 1, H, W) GT binarizado.
    polys_batch: lista de listas de polígonos compactados.

    Versão vetorizada de accumulate_batch_reference (a da versão submetida),
    com o mesmo resultado contador a contador: as comparações `probs > t` são
    feitas no mesmo dtype das probabilidades (float16 sob autocast), os
    contadores de pixel saem de uma redução única para todos os limiares, e a
    máscara de cada polígono é desenhada uma vez (no recorte do seu retângulo,
    com o mesmo recorte à imagem do fillPoly), não uma vez por limiar.
    """
    probs = torch.sigmoid(preds_logits)
    p = probs[:, 0]                                   # (B, H, W), dtype original
    gt = masks[:, 0] > 0                              # (B, H, W)
    B, H, W = p.shape
    thr = torch.tensor(threshold_candidates, dtype=p.dtype, device=p.device).view(-1, 1, 1, 1)
    pred = p.unsqueeze(0) > thr                       # (T, B, H, W)
    tp = (pred & gt).sum(dim=(2, 3))
    pred_sum = pred.sum(dim=(2, 3))
    gt_sum = gt.sum(dim=(1, 2))                       # (B,)
    fp = pred_sum - tp
    fn = gt_sum.unsqueeze(0) - tp
    tn = H * W - tp - fp - fn
    tp, fp, fn, tn = (x.cpu().numpy().tolist() for x in (tp, fp, fn, tn))
    pred_sum = pred_sum.cpu().numpy().tolist()
    gt_sum = gt_sum.cpu().numpy().tolist()

    # Cobertura de polígonos: contagem de pixels acima de cada limiar dentro do polígono
    p_np = p.detach().cpu().numpy()
    thr_np = np.asarray(threshold_candidates, dtype=p_np.dtype)
    cov_levels = (0.25, 0.50, 0.60, 0.75, 0.90)
    cov_keys = ('polys_cov25', 'polys_cov50', 'polys_cov60', 'polys_cov75', 'polys_cov90')
    poly_hits = np.zeros((len(threshold_candidates), len(cov_levels)), dtype=np.int64)
    n_polys = 0
    for i in range(B):
        for poly_obj in decompact_poly_fom_np(polys_batch[i]):
            pts = np.array(poly_obj.points, dtype=np.int32).reshape(-1, 2)
            x0, y0 = max(int(pts[:, 0].min()), 0), max(int(pts[:, 1].min()), 0)
            x1, y1 = min(int(pts[:, 0].max()), W - 1), min(int(pts[:, 1].max()), H - 1)
            if x1 < x0 or y1 < y0:
                continue                              # polígono todo fora da imagem: área 0
            crop = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.uint8)
            cv2.fillPoly(crop, [(pts - [x0, y0]).reshape(-1, 1, 2)], 1)
            area = int(crop.sum())
            if area == 0:
                continue
            vals = p_np[i, y0:y1 + 1, x0:x1 + 1][crop.astype(bool)]
            covered = (vals[None, :] > thr_np[:, None]).sum(axis=1)   # (T,)
            coverage = covered / area
            n_polys += 1
            for j, lvl in enumerate(cov_levels):
                poly_hits[:, j] += coverage >= lvl

    for k, t in enumerate(threshold_candidates):
        s = accumulator[t]
        for i in range(B):
            tp_i, fp_i, fn_i, tn_i = tp[k][i], fp[k][i], fn[k][i], tn[k][i]
            s['tp'] += tp_i
            s['fp'] += fp_i
            s['fn'] += fn_i
            s['tn'] += tn_i
            dice_tile = (2 * tp_i + 1e-6) / (2 * tp_i + fp_i + fn_i + 1e-6)
            iou_tile = (tp_i + 1e-6) / (tp_i + fp_i + fn_i + 1e-6)
            s['tile_dice'].append(dice_tile)
            s['tile_iou'].append(iou_tile)
            if gt_sum[i] > 0:
                recall_tile = tp_i / (tp_i + fn_i) if (tp_i + fn_i) > 0 else 0.0
                s['pos_tile_recall'].append(recall_tile)
                s['pos_tile_dice'].append(dice_tile)
            else:
                s['neg_tiles_total'] += 1
                if pred_sum[k][i] > 0:
                    s['neg_tiles_with_fp'] += 1
        s['polys_total'] += n_polys
        for j, key in enumerate(cov_keys):
            s[key] += int(poly_hits[k, j])


def accumulate_batch_reference(preds_logits, masks, polys_batch, accumulator, threshold_candidates):
    """Implementação da versão submetida, mantida para conferir a vetorizada."""
    probs = torch.sigmoid(preds_logits)

    for t in threshold_candidates:
        pred_bin = (probs > t).float()
        s = accumulator[t]

        for i in range(preds_logits.size(0)):
            pred_i = pred_bin[i].squeeze(0)   # (H, W)
            mask_i = masks[i].squeeze(0)       # (H, W)

            tp_i = (pred_i * mask_i).sum().item()
            fp_i = (pred_i * (1 - mask_i)).sum().item()
            fn_i = ((1 - pred_i) * mask_i).sum().item()
            tn_i = ((1 - pred_i) * (1 - mask_i)).sum().item()

            tp_i = int(tp_i)
            fp_i = int(fp_i)
            fn_i = int(fn_i)
            tn_i = int(tn_i)

            s['tp'] += tp_i
            s['fp'] += fp_i
            s['fn'] += fn_i
            s['tn'] += tn_i

            dice_tile = (2 * tp_i + 1e-6) / (2 * tp_i + fp_i + fn_i + 1e-6)
            iou_tile = (tp_i + 1e-6) / (tp_i + fp_i + fn_i + 1e-6)
            s['tile_dice'].append(dice_tile)
            s['tile_iou'].append(iou_tile)

            gt_sum = mask_i.sum().item()
            if gt_sum > 0:
                # Tile GT-positivo
                recall_tile = tp_i / (tp_i + fn_i) if (tp_i + fn_i) > 0 else 0.0
                s['pos_tile_recall'].append(recall_tile)
                s['pos_tile_dice'].append(dice_tile)
            else:
                # Tile GT-negativo
                s['neg_tiles_total'] += 1
                if pred_i.sum().item() > 0:
                    s['neg_tiles_with_fp'] += 1

            # Cobertura de polígonos
            pred_mask_np = pred_i.cpu().numpy().astype(np.uint8)
            image_polys = decompact_poly_fom_np(polys_batch[i])

            for p in image_polys:
                poly = np.array(p.points, dtype=np.int32).reshape(-1, 1, 2)
                polygon_mask = np.zeros_like(pred_mask_np)
                cv2.fillPoly(polygon_mask, [poly], 1)

                poly_area = polygon_mask.sum()
                if poly_area == 0:
                    continue

                s['polys_total'] += 1
                coverage = np.logical_and(pred_mask_np, polygon_mask).sum() / poly_area

                if coverage >= 0.25:
                    s['polys_cov25'] += 1
                if coverage >= 0.50:
                    s['polys_cov50'] += 1
                if coverage >= 0.60:
                    s['polys_cov60'] += 1
                if coverage >= 0.75:
                    s['polys_cov75'] += 1
                if coverage >= 0.90:
                    s['polys_cov90'] += 1


def choose_best_threshold(accumulator, threshold_candidates):
    """Seleciona o threshold com maior dice_micro; desempate pelo maior threshold."""
    best_thresh = threshold_candidates[0]
    best_key = (-1.0, -1.0)
    for t in threshold_candidates:
        s = accumulator[t]
        tp, fp, fn = s['tp'], s['fp'], s['fn']
        denom = 2 * tp + fp + fn
        dice_micro = (2 * tp) / denom if denom else 0.0
        key = (dice_micro, t)
        if key > best_key:
            best_key = key
            best_thresh = t
    return best_thresh


def compute_epoch_metrics(accumulator, chosen_threshold):
    """Extrai todas as métricas do threshold escolhido."""
    s = accumulator[chosen_threshold]
    tp, fp, fn, tn = s['tp'], s['fp'], s['fn'], s['tn']
    total = tp + fp + fn + tn

    precision   = tp / (tp + fp)     if (tp + fp) else 0.0
    recall      = tp / (tp + fn)     if (tp + fn) else 0.0
    f1_score    = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    specificity = tn / (tn + fp)     if (tn + fp) else 0.0
    accuracy    = (tp + tn) / total  if total else 0.0
    fp_ratio    = fp / (tp + fp)     if (tp + fp) else 0.0   # = 1 − precision
    fn_ratio    = fn / (tp + fn)     if (tp + fn) else 0.0   # = 1 − recall
    dice_micro  = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    iou_micro   = tp / (tp + fp + fn)            if (tp + fp + fn)     else 0.0
    dice_macro  = float(np.mean(s['tile_dice'])) if s['tile_dice'] else 0.0
    iou_macro   = float(np.mean(s['tile_iou']))  if s['tile_iou']  else 0.0

    pos_recall = np.array(s['pos_tile_recall']) if s['pos_tile_recall'] else np.array([0.0])
    pos_dice   = np.array(s['pos_tile_dice'])   if s['pos_tile_dice']   else np.array([0.0])
    neg_total  = s['neg_tiles_total']

    return {
        'pred_threshold': chosen_threshold,
        'dice_macro': dice_macro, 'dice_micro': dice_micro,
        'iou_macro':  iou_macro,  'iou_micro':  iou_micro,
        'precision': precision, 'recall': recall,
        'f1_score': f1_score, 'specificity': specificity, 'accuracy': accuracy,
        'fp_ratio': fp_ratio, 'fn_ratio': fn_ratio,
        'target_recall_cov25': s['polys_cov25'] / s['polys_total'] if s['polys_total'] else 0.0,
        'target_recall_cov50': s['polys_cov50'] / s['polys_total'] if s['polys_total'] else 0.0,
        'target_recall_cov60': s['polys_cov60'] / s['polys_total'] if s['polys_total'] else 0.0,
        'target_recall_cov75': s['polys_cov75'] / s['polys_total'] if s['polys_total'] else 0.0,
        'target_recall_cov90': s['polys_cov90'] / s['polys_total'] if s['polys_total'] else 0.0,
        'positive_tile_recall_mean': float(np.mean(pos_recall)),
        'positive_tile_recall_std':  float(np.std(pos_recall)),
        'positive_tile_recall_p10':  float(np.percentile(pos_recall, 10)),
        'positive_tile_dice_mean':   float(np.mean(pos_dice)),
        'positive_tile_dice_std':    float(np.std(pos_dice)),
        'positive_tile_dice_p10':    float(np.percentile(pos_dice, 10)),
        'negative_tile_empty_rate':  (neg_total - s['neg_tiles_with_fp']) / neg_total if neg_total else 0.0,
        'negative_tile_fp_rate':     s['neg_tiles_with_fp'] / neg_total if neg_total else 0.0,
    }
