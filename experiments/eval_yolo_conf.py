#!/usr/bin/env python3
"""Varredura do conf da YOLO num run, com a grade estendida abaixo de 0,05
(revisão COMPAG, R2.10), e a rota "sem buffer + dilatação depois".

1. Inferência (GPU), uma vez por tile, com conf = BASE_CONF e o protocolo de
   train_yolo.eval_utils.predict_kwargs. Para cada tile grava o mapa do maior
   score por pixel (instance_score_map), já no espaço do GT, como PNG uint16
   q = floor(score * 10000). Como o conf só descarta instâncias e o NMS/top-k
   do ultralytics não depende dele, a máscara com conf = c é exatamente
   q >= 10000 c. Os mapas ficam em <out>/score_maps/{valid,test}/ e servem às
   análises seguintes (métricas de área, raio, TR por tamanho).
2. Métricas (CPU) a partir dos mapas, pelo mesmo accumulate_batch do treino,
   com os confs da grade no lugar dos limiares de probabilidade.
   - rota "alvo": GT = --masks-dirname (a máscara com que o run treinou).
   - rota "dilatação depois" (--post-dilation, runs sem buffer): o mapa é
     dilatado em tons de cinza (dilatar e limiarizar comutam) pelo raio de
     1,5 m (15 px a 512 px, o da versão submetida) e comparado com
     masks_buffer. Protocolo do artigo: reusa o conf escolhido na rota alvo.
     O conf recalibrado depois da dilatação vai junto, só como informação.
   O conf é escolhido na validação pelo maior Dice Micro, desempate pelo
   maior conf (mesma regra de choose_best_threshold).

Saída em <out> (padrão <run>/conf_sweep): sweep.csv, selected.json,
metrics_selected.csv e os mapas.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from train.metrics import accumulate_batch, compute_epoch_metrics, init_accumulator
from train_yolo.eval_utils import MAX_DET, EvalSplit, instance_score_map, predict_each

BASE_CONF = 0.005
CONF_GRID = [0.005, 0.01, 0.02, 0.03, 0.04] + [round(c, 2) for c in np.arange(0.05, 0.901, 0.05)]
Q = 10000                      # quantização do score no PNG
TILE_METERS = 50.0
LOGIT_EPS = 1e-9
SPLITS = ("valid", "test")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True, help="pasta com best_model.pt e best_state.json")
    p.add_argument("--data", type=Path, required=True, help="pasta do fold (valid/test)")
    p.add_argument("--masks-dirname", required=True, help="GT da rota alvo (masks_buffer ou masks_no_buffer)")
    p.add_argument("--post-dilation", action="store_true", help="avalia também a rota com dilatação depois")
    p.add_argument("--radius-m", type=float, default=1.5)
    p.add_argument("--img-size", type=int, default=512)
    p.add_argument("--device", default="0")
    p.add_argument("--torch-threads", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=16, help="tiles por chamada do accumulate_batch")
    p.add_argument("--out", type=Path, default=None)
    return p.parse_args()


def infer_maps(run_dir, data, img_size, device, out):
    """Passo 1: mapas de score. Pula o split se todos os mapas já existem."""
    model = None
    for split in SPLITS:
        imgs = sorted((data / split / "images").glob("*"))
        sdir = out / "score_maps" / split
        scores_json = out / "score_maps" / f"{split}_scores.json"
        if scores_json.exists() and all((sdir / f"{p.stem}.png").exists() for p in imgs):
            continue
        if model is None:
            from ultralytics import YOLO
            model = YOLO(str(run_dir / "best_model.pt"))
        sdir.mkdir(parents=True, exist_ok=True)
        scores = {}
        for p, res in tqdm(zip(imgs, predict_each(model, imgs, img_size, device, BASE_CONF)),
                           total=len(imgs), desc=f"[{split}] inferência", leave=False):
            smap = instance_score_map(res, img_size)
            q = np.floor(smap.astype(np.float64) * Q).astype(np.uint16)
            Image.fromarray(q).save(sdir / f"{p.stem}.png")
            scores[p.stem] = [] if res.boxes is None else [float(s) for s in res.boxes.conf.cpu().numpy()]
        tmp = scores_json.with_suffix(".tmp")
        tmp.write_text(json.dumps(scores), encoding="utf-8")
        tmp.replace(scores_json)
    if model is not None:
        del model
        torch.cuda.empty_cache()


def effective_thresholds():
    """accumulate_batch liga o pixel se p > t. Com p = q / Q, q >= Q c equivale
    a p > c - 0,5/Q."""
    return [c - 0.5 / Q for c in CONF_GRID]


def sweep_split(out, data, split, masks_dirname, img_size, kernel, batch_size):
    ev = EvalSplit(data, split, img_size, masks_dirname=masks_dirname)
    thr = effective_thresholds()
    acc = init_accumulator(thr)
    sdir = out / "score_maps" / split
    buf_p, buf_m, buf_poly = [], [], []

    def flush():
        p = torch.from_numpy(np.stack(buf_p)).double().unsqueeze(1).clamp(LOGIT_EPS, 1 - LOGIT_EPS)
        m = torch.from_numpy(np.stack(buf_m)).unsqueeze(1)
        accumulate_batch(torch.logit(p), m, list(buf_poly), acc, thr)
        buf_p.clear(), buf_m.clear(), buf_poly.clear()

    for i, img in enumerate(ev.img_paths):
        q = np.array(Image.open(sdir / f"{img.stem}.png"))
        assert q.shape == (img_size, img_size), (img, q.shape)
        if kernel is not None:
            q = cv2.dilate(q, kernel)
        buf_p.append(q.astype(np.float64) / Q)
        buf_m.append(ev.load_gt_mask(i))
        buf_poly.append(ev.polys[i])
        if len(buf_p) == batch_size:
            flush()
    if buf_p:
        flush()
    return {c: compute_epoch_metrics(acc, t) for c, t in zip(CONF_GRID, thr)}


def pick(rows_by_conf):
    return max(CONF_GRID, key=lambda c: (rows_by_conf[c]["dice_micro"], c))


def main():
    args = parse_args()
    torch.set_num_threads(args.torch_threads)
    cv2.setNumThreads(args.torch_threads)
    out = args.out or (args.run_dir / "conf_sweep")
    out.mkdir(parents=True, exist_ok=True)
    infer_maps(args.run_dir, args.data, args.img_size, args.device, out)

    r = int(args.radius_m * 100 / (TILE_METERS * 100 / args.img_size))
    routes = {"alvo": (args.masks_dirname, None)}
    if args.post_dilation:
        assert args.masks_dirname != "masks_buffer", "dilatação depois é para runs sem buffer"
        routes["dilatacao_depois"] = ("masks_buffer", cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))

    det = {}
    for split in SPLITS:
        s = json.loads((out / "score_maps" / f"{split}_scores.json").read_text())
        det[split] = {c: float(np.mean([sum(x >= c for x in v) for v in s.values()])) for c in CONF_GRID}
        det[split]["max_det_hit"] = sum(len(v) >= MAX_DET for v in s.values())

    res = {route: {split: sweep_split(out, args.data, split, gt, args.img_size, k, args.batch_size)
                   for split in SPLITS} for route, (gt, k) in routes.items()}

    rows = []
    for route in res:
        for split in SPLITS:
            for c in CONF_GRID:
                m = dict(res[route][split][c])
                m.pop("pred_threshold")
                rows.append({"route": route, "split": split, "conf": c, "det_mean": det[split][c], **m})
    with open(out / "sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    best_state = json.loads((args.run_dir / "best_state.json").read_text())
    conf_alvo = pick(res["alvo"]["valid"])
    sel = {"run_dir": str(args.run_dir), "data": str(args.data), "masks_dirname": args.masks_dirname,
           "best_epoch": best_state["epoch"], "conf_grid": CONF_GRID, "base_conf": BASE_CONF,
           "max_det": MAX_DET, "tiles_no_max_det": {s: det[s]["max_det_hit"] for s in SPLITS},
           "alvo": {"conf": conf_alvo, "conf_na_borda": conf_alvo in (CONF_GRID[0], CONF_GRID[-1])}}
    sel_rows = [{"route": "alvo", "conf": conf_alvo, "criterio": "dice_micro_valid", **{
        f"{s}_{k}": v for s in SPLITS for k, v in res["alvo"][s][conf_alvo].items() if k != "pred_threshold"}}]
    if "dilatacao_depois" in res:
        conf_recal = pick(res["dilatacao_depois"]["valid"])
        sel["dilatacao_depois"] = {"conf_reusado": conf_alvo, "conf_recalibrado_info": conf_recal,
                                   "radius_px": r, "radius_m_efetivo": r * TILE_METERS / args.img_size}
        for label, c in (("dilatacao_depois", conf_alvo), ("dilatacao_depois_recal", conf_recal)):
            sel_rows.append({"route": label, "conf": c, "criterio": "conf_da_rota_alvo" if label == "dilatacao_depois"
                             else "dice_micro_valid_dilatado", **{
                                 f"{s}_{k}": v for s in SPLITS for k, v in res["dilatacao_depois"][s][c].items()
                                 if k != "pred_threshold"}})
    (out / "selected.json").write_text(json.dumps(sel, indent=2), encoding="utf-8")
    with open(out / "metrics_selected.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sel_rows[0]))
        w.writeheader()
        w.writerows(sel_rows)
    for row in sel_rows:
        print(f"{args.run_dir.name} {row['route']}: conf={row['conf']} val TR@60={row['valid_target_recall_cov60']:.4f} "
              f"dice={row['valid_dice_micro']:.4f} | test TR@60={row['test_target_recall_cov60']:.4f} "
              f"dice={row['test_dice_micro']:.4f} fp={row['test_fp_ratio']:.4f}")


if __name__ == "__main__":
    main()
