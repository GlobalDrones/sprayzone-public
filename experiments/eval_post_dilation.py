#!/usr/bin/env python3
"""Rota "treino sem buffer + dilatação depois" para um run de U-Net.

Carrega o best_model.pth de um run treinado sem buffer, dilata o mapa de
probabilidade pelo raio do buffer (dilatação em tons de cinza: como limiarizar
é monotônico, dilate(p) > t == dilate(p > t)), reescolhe o limiar na validação
por Dice Micro sob o mesmo pós-processamento e avalia o teste contra as
máscaras COM buffer do fold. Os polígonos do TR@k são os rótulos originais,
como nas outras avaliações. Mesmo método do post_buffer_eval.py da versão
submetida, mas por run e com as máscaras regeneradas pelo create_masks.py
corrigido.

O raio padrão é 15 px a 512 px (1,5 m / 9,766 cm/px = 15,36 px, truncado),
que é o da versão submetida (≈ 1,46 m). --radius-m permite outros raios.

Saída: <run>/post_dilation_<tag>/{valid_metrics.csv,test_metrics.csv,
test_metrics_ckpt_threshold.csv,info.json}
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from train.dataset import SegDataset, collate_seg_batch
from train.metrics import (
    THRESHOLD_CANDIDATES, accumulate_batch, choose_best_threshold,
    compute_epoch_metrics, init_accumulator,
)
from train.model import build_model
from train.train import save_test_metrics_csv

TILE_METERS = 50.0
EPS = 1e-6


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True, help="pasta do fold (train/valid/test)")
    p.add_argument("--gt-masks-dirname", default="masks_buffer")
    p.add_argument("--radius-m", type=float, default=1.5)
    p.add_argument("--img-size", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--torch-threads", type=int, default=4)
    p.add_argument("--resize-cache", type=Path, default=None)
    return p.parse_args()


def radius_px(radius_m: float, img_size: int) -> int:
    return int(radius_m * 100 / (TILE_METERS * 100 / img_size))


@torch.no_grad()
def accumulate_split(model, ds, device, kernel, batch_size):
    acc = init_accumulator(THRESHOLD_CANDIDATES)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2,
                        collate_fn=collate_seg_batch)
    n = 0
    for imgs, masks, polys in loader:
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            logits = model(imgs.to(device))
        probs = torch.sigmoid(logits.float()).squeeze(1).cpu().numpy()
        if kernel is not None:
            probs = np.stack([cv2.dilate(p, kernel) for p in probs])
        probs_t = torch.from_numpy(probs).unsqueeze(1).to(device).clamp(EPS, 1 - EPS)
        accumulate_batch(torch.log(probs_t / (1 - probs_t)), masks.to(device), polys,
                         acc, THRESHOLD_CANDIDATES)
        n += imgs.size(0)
    assert n == len(ds)
    return acc


def main():
    args = parse_args()
    torch.set_num_threads(args.torch_threads)
    cv2.setNumThreads(args.torch_threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = json.loads((args.run_dir / "config.json").read_text(encoding="utf-8"))
    assert config.get("masks_dirname", "masks") != "masks_buffer", "run treinado com buffer"
    model = build_model(config["encoder"], pretrained=False, dropout=config["dropout"]).to(device)
    ckpt = torch.load(args.run_dir / "best_model.pth", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    r = radius_px(args.radius_m, args.img_size)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2) if r > 0 else None
    tag = f"r{args.radius_m:g}m"
    out = args.run_dir / f"post_dilation_{tag}"
    out.mkdir(exist_ok=True)

    accs = {}
    for split in ("valid", "test"):
        ds = SegDataset(args.data, split, args.img_size, masks_dirname=args.gt_masks_dirname,
                        resize_cache=args.resize_cache)
        accs[split] = accumulate_split(model, ds, device, kernel, args.batch_size)

    thr = choose_best_threshold(accs["valid"], THRESHOLD_CANDIDATES)
    save_test_metrics_csv(compute_epoch_metrics(accs["valid"], thr), ckpt["epoch"], thr, out, "valid_metrics.csv")
    save_test_metrics_csv(compute_epoch_metrics(accs["test"], thr), ckpt["epoch"], thr, out, "test_metrics.csv")
    ckpt_thr = ckpt["best_pred_threshold"]
    save_test_metrics_csv(compute_epoch_metrics(accs["test"], ckpt_thr), ckpt["epoch"], ckpt_thr, out,
                          "test_metrics_ckpt_threshold.csv")
    info = {"radius_m": args.radius_m, "radius_px_at_img_size": r,
            "radius_m_effective": r * TILE_METERS / args.img_size,
            "threshold_recalibrated_on_valid": thr, "checkpoint_threshold": ckpt_thr,
            "gt_masks_dirname": args.gt_masks_dirname, "data": str(args.data)}
    (out / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    t = compute_epoch_metrics(accs["test"], thr)
    print(f"{args.run_dir.name} {tag}: thr={thr} test TR@60={t['target_recall_cov60']:.4f} "
          f"dice={t['dice_micro']:.4f} fp_ratio={t['fp_ratio']:.4f}")


if __name__ == "__main__":
    main()
