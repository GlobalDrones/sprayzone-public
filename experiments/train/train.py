import argparse
import csv
import json
import os
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from train.dataset import SegDataset, collate_seg_batch
from train.losses import get_loss_fn
from train.metrics import (
    THRESHOLD_CANDIDATES, init_accumulator, accumulate_batch,
    choose_best_threshold, compute_epoch_metrics,
)
from train.model import build_model
from train.plots import save_training_plots, save_test_predictions_grid


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, default="./runs")
    p.add_argument("--run-name", type=str, default="exp")
    p.add_argument("--encoder", type=str, default="resnet50")
    p.add_argument("--img-size", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--augment",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Ativa/desativa augmentation fotométrico e geométrico no split de treino.",
    )
    p.add_argument("--dropout", type=float, default=0.0,
                   help="Dropout2d aplicado no decoder antes da segmentation head. "
                        "Valor entre 0.0 e 1.0 (exclusivo). "
                        "0 = desativado; valores típicos: 0.1–0.5. "
                        "Ex: --dropout 0.3")
    p.add_argument("--patience", type=int, default=0,
                   help="Early stopping: para após N épocas sem melhora no critério de checkpoint (0 = desativado).")
    p.add_argument("--min-select-epoch", type=int, default=0,
                   help="Aquecimento: épocas antes desta não concorrem a melhor checkpoint nem contam "
                        "para a paciência. Na revisão, 10: sem isso, runs sem buffer escolhiam épocas "
                        "2–4 que marcam quase tudo (TR@60 de validação alto, FP Ratio ~0,95) e paravam "
                        "na época ~22. 0 = comportamento da versão submetida.")
    p.add_argument("--masks-dirname", type=str, default="masks",
                   help="Pasta das máscaras dentro de cada split (ex.: masks_buffer, masks_no_buffer).")
    p.add_argument("--seed", type=int, default=None,
                   help="Seed de torch, numpy, random, da ordem do DataLoader e do Albumentations "
                        "(um fluxo por época e por worker). Sem seed, o comportamento é o da versão submetida.")
    p.add_argument("--resume", action="store_true",
                   help="Retoma o run de --run-name a partir de last_state.pth, se existir.")
    p.add_argument("--torch-threads", type=int, default=4,
                   help="Threads de CPU do processo principal (torch e OpenCV).")
    p.add_argument("--resize-cache", type=Path, default=None,
                   help="Pasta para cachear imagens e máscaras já redimensionadas para --img-size "
                        "(PNG sem perda; mesma entrada da rede, sem decodificar o JPEG grande a cada época).")
    p.add_argument("--save-predictions", action=argparse.BooleanOptionalAction, default=True,
                   help="Grava os mapas de probabilidade do melhor modelo em valid e test (PNG uint8, img-size).")
    return p.parse_args()


# =========================================================================
# Reprodutibilidade
# =========================================================================
def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def worker_init_fn(worker_id: int):
    """Cada worker recebe do DataLoader um torch.initial_seed() distinto e
    determinístico (derivado do gerador do loader). Dele saem as seeds de
    numpy, random e do Albumentations, que ignora as seeds globais."""
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    info = torch.utils.data.get_worker_info()
    ds = info.dataset if info is not None else None
    if ds is not None and hasattr(ds, "augment_tf"):
        ds.augment_tf.set_random_seed(worker_seed)


def epoch_seed(seed: int, epoch: int) -> int:
    """Seed do gerador do DataLoader de treino em cada época. Torna a época
    reprodutível isoladamente, o que mantém a retomada equivalente."""
    return (seed * 1_000_003 + epoch) % 2**63


def atomic_torch_save(obj, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


# =========================================================================
# 3. RUN EPOCH — retorna (loss, accumulator, n_samples)
# =========================================================================
def run_epoch(model, loader, optimizer, scaler, criterion, device, is_train):
    accumulator = init_accumulator(THRESHOLD_CANDIDATES)
    total_loss = 0.0
    n_samples = 0

    if is_train:
        model.train()
    else:
        model.eval()

    desc = "Treinando" if is_train else "Validando"
    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for imgs, masks, polys in tqdm(loader, desc=desc, leave=False, unit="it"):
            imgs = imgs.to(device)
            masks = masks.to(device)
            n_samples += imgs.size(0)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                preds = model(imgs)
                loss = criterion(preds, masks)

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            total_loss += loss.item()
            accumulate_batch(preds.detach(), masks.detach(), polys,
                             accumulator, THRESHOLD_CANDIDATES)

    return total_loss / len(loader), accumulator, n_samples


def save_to_csv(epoch, best_pred_threshold, train_metrics, val_metrics, csv_path):
    file_exists = csv_path.exists()

    # Ordem fixa das métricas (exclui pred_threshold dos dicts)
    metric_keys = [k for k in train_metrics if k != 'pred_threshold']

    fieldnames = ['epoch', 'best_pred_threshold']
    for split in ('train', 'val'):
        for k in metric_keys:
            fieldnames.append(f'{split}_{k}')

    with open(csv_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists or f.tell() == 0:
            writer.writeheader()
        row = {'epoch': epoch, 'best_pred_threshold': best_pred_threshold}
        for k in metric_keys:
            row[f'train_{k}'] = train_metrics[k]
            row[f'val_{k}'] = val_metrics[k]
        writer.writerow(row)
        f.flush()


def truncate_metrics_csv(csv_path: Path, last_epoch: int):
    """Na retomada, descarta linhas de épocas posteriores ao último estado salvo."""
    if not csv_path.exists():
        return
    with open(csv_path, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
        fieldnames = rows[0].keys() if rows else None
    if fieldnames is None:
        return
    keep = [r for r in rows if int(r['epoch']) <= last_epoch]
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(keep)


def save_test_metrics_csv(test_metrics, best_epoch, best_pred_threshold, output_dir,
                          filename='test_metrics.csv'):
    """Cria <filename> (default test_metrics.csv) com uma única linha."""
    csv_path = Path(output_dir) / filename
    metric_keys = [k for k in test_metrics if k != 'pred_threshold']
    fieldnames = ['best_epoch', 'best_pred_threshold'] + metric_keys

    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        row = {'best_epoch': best_epoch, 'best_pred_threshold': best_pred_threshold}
        for k in metric_keys:
            row[k] = test_metrics[k]
        writer.writerow(row)


def save_probability_maps(model, dataset, device, out_dir: Path, batch_size: int):
    """Grava sigmoid(logits) do modelo, em PNG uint8 (0–255) no tamanho de
    entrada da rede, com o mesmo nome da imagem. Base das análises pós-treino
    (métricas de área, varredura do raio, TR por tamanho)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0,
                        collate_fn=collate_seg_batch)
    model.eval()
    idx = 0
    with torch.no_grad():
        for imgs, _, _ in loader:
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                logits = model(imgs.to(device))
            probs = torch.sigmoid(logits.float()).squeeze(1).cpu().numpy()
            for prob in probs:
                name = dataset.img_paths[idx].stem + ".png"
                Image.fromarray(np.round(prob * 255).astype(np.uint8)).save(out_dir / name)
                idx += 1
    assert idx == len(dataset)


def main():
    args = parse_args()
    if args.epochs < 1:
        raise ValueError("--epochs deve ser maior que zero")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(args.torch_threads)
    cv2.setNumThreads(args.torch_threads)

    run_dir = args.output / args.run_name
    args.output.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "best_model.pth"
    last_path = run_dir / "last_state.pth"
    csv_path = run_dir / "metrics.csv"
    plots_path = run_dir / "metrics.png"
    test_grid_path = run_dir / "test_predictions_grid.png"
    config_path = run_dir / "config.json"

    resuming = False
    if run_dir.exists():
        if not args.resume:
            raise FileExistsError(
                f"A execução {run_dir} já existe; use outro --run-name, "
                "mova a pasta existente ou passe --resume."
            )
        if (run_dir / "test_metrics.csv").exists():
            print(f"{run_dir} já terminou (test_metrics.csv existe); nada a fazer.")
            return
        resuming = last_path.exists()
    else:
        run_dir.mkdir()

    if args.seed is not None:
        seed_everything(args.seed)

    # Salva configurações do treino em JSON para reprodutibilidade
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config["device"] = device
    config["threshold_candidates"] = THRESHOLD_CANDIDATES
    if not resuming:
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)

    print(f"\n{'─'*52}")
    print(f"  Experimento : {args.run_name}")
    print(f"  Dataset     : {args.data} (máscaras: {args.masks_dirname})")
    print(f"  Encoder     : {args.encoder}")
    print(f"  Saída       : {run_dir}")
    print(f"  Device      : {device}")
    print(f"  Seed        : {args.seed}")
    print(f"  Augmentation: {'ativado' if args.augment else 'desativado'}")
    print(f"  Dropout     : {args.dropout}")
    print(f"  Early Stop  : {'patience=' + str(args.patience) if args.patience > 0 else 'desativado'}")
    print(f"  Épocas {args.epochs}  |  LR {args.lr}  |  Batch {args.batch_size}")
    print(f"{'─'*52}\n")

    train_gen = torch.Generator()
    loader_kw = dict(num_workers=args.workers, pin_memory=(device == "cuda"),
                     collate_fn=collate_seg_batch)
    if args.seed is not None:
        loader_kw["worker_init_fn"] = worker_init_fn

    train_loader = DataLoader(
        SegDataset(args.data, "train", args.img_size, augment=args.augment,
                   masks_dirname=args.masks_dirname,
                   resize_cache=args.resize_cache),
        batch_size=args.batch_size, shuffle=True,
        generator=train_gen if args.seed is not None else None,
        **loader_kw,
    )
    val_loader = DataLoader(
        SegDataset(args.data, "valid", args.img_size, masks_dirname=args.masks_dirname,
                   resize_cache=args.resize_cache),
        batch_size=args.batch_size, shuffle=False, **loader_kw,
    )

    model = build_model(args.encoder, dropout=args.dropout).to(device)
    loss_fn = get_loss_fn()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_recall_cov60 = 0.0
    best_val_precision = 0.0
    best_epoch = 0
    no_improve = 0
    start_epoch = 1
    training_done = False

    if resuming:
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state['model_state_dict'])
        optimizer.load_state_dict(state['optimizer_state_dict'])
        scaler.load_state_dict(state['scaler_state_dict'])
        scheduler.load_state_dict(state['scheduler_state_dict'])
        best_val_recall_cov60 = state['best_val_recall_cov60']
        best_val_precision = state['best_val_precision']
        best_epoch = state['best_epoch']
        no_improve = state['no_improve']
        start_epoch = state['epoch'] + 1
        training_done = state.get('training_done', False)
        truncate_metrics_csv(csv_path, state['epoch'])
        print(f"Retomando de {last_path} (época {state['epoch']} concluída, "
              f"melhor época {best_epoch}, sem melhora há {no_improve}).")
    elif csv_path.exists():
        csv_path.unlink()   # pasta criada por uma tentativa que caiu antes da 1ª época

    epoch_bar = tqdm(range(start_epoch, args.epochs + 1), desc="Épocas", unit="ep")

    for epoch in ([] if training_done else epoch_bar):
        if args.seed is not None:
            train_gen.manual_seed(epoch_seed(args.seed, epoch))
            torch.manual_seed(epoch_seed(args.seed, epoch) + 1)  # dropout da época

        train_loss, train_accum, n_train = run_epoch(
            model, train_loader, optimizer, scaler, loss_fn, device, is_train=True
        )
        val_loss, val_accum, n_val = run_epoch(
            model, val_loader, None, None, loss_fn, device, is_train=False
        )

        # Verificação de integridade
        assert n_train == len(train_loader.dataset), \
            f"Train: esperado {len(train_loader.dataset)}, processado {n_train}"
        assert n_val == len(val_loader.dataset), \
            f"Val: esperado {len(val_loader.dataset)}, processado {n_val}"

        # Threshold escolhido pela validação completa
        best_pred_threshold = choose_best_threshold(val_accum, THRESHOLD_CANDIDATES)

        # Métricas de ambos os splits no mesmo threshold
        train_metrics = compute_epoch_metrics(train_accum, best_pred_threshold)
        val_metrics = compute_epoch_metrics(val_accum, best_pred_threshold)
        train_metrics['loss'] = train_loss
        val_metrics['loss'] = val_loss

        scheduler.step()
        save_to_csv(epoch, best_pred_threshold, train_metrics, val_metrics, csv_path)
        save_training_plots(csv_path, plots_path, args.encoder)

        # Critério de checkpoint: maior recall_cov60, desempate por precision.
        # Antes de --min-select-epoch a época não concorre nem conta para a
        # paciência (ver parse_args).
        eligible = epoch >= args.min_select_epoch
        is_better = eligible and (
            val_metrics['target_recall_cov60'] > best_val_recall_cov60 or
            (val_metrics['target_recall_cov60'] == best_val_recall_cov60
             and val_metrics['precision'] > best_val_precision)
        )
        if not eligible:
            pass
        elif is_better:
            best_val_recall_cov60 = val_metrics['target_recall_cov60']
            best_val_precision = val_metrics['precision']
            best_epoch = epoch
            no_improve = 0
            atomic_torch_save({
                'model_state_dict':        model.state_dict(),
                'epoch':                   epoch,
                'best_pred_threshold':     float(best_pred_threshold),
                'val_target_recall_cov60': float(val_metrics['target_recall_cov60']),
                'val_precision':           float(val_metrics['precision']),
            }, ckpt_path)
        else:
            no_improve += 1

        stop = (args.patience > 0 and no_improve >= args.patience) or epoch == args.epochs

        # Estado completo da época, para retomar depois de uma queda do container
        atomic_torch_save({
            'model_state_dict':      model.state_dict(),
            'optimizer_state_dict':  optimizer.state_dict(),
            'scaler_state_dict':     scaler.state_dict(),
            'scheduler_state_dict':  scheduler.state_dict(),
            'epoch':                 epoch,
            'best_val_recall_cov60': best_val_recall_cov60,
            'best_val_precision':    best_val_precision,
            'best_epoch':            best_epoch,
            'no_improve':            no_improve,
            'training_done':         stop,
        }, last_path)

        epoch_bar.set_postfix({
            "Loss": f"{train_loss:.4f}",
            "Cov60": f"{val_metrics['target_recall_cov60']:.4f}",
            "Prec": f"{val_metrics['precision']:.4f}",
            "Best": f"ep{best_epoch}",
            "Pat": f"{no_improve}/{args.patience}" if args.patience > 0 else "off",
        })

        # Early stopping — mesmo critério que o checkpoint
        if args.patience > 0 and no_improve >= args.patience:
            print(f"\n⏹ Early stopping na época {epoch}")
            break

    # =========================================================================
    # AVALIAÇÃO FINAL NO TEST SET
    # =========================================================================
    print("\nExecutando predições no conjunto de teste...")
    test_ds = SegDataset(args.data, "test", args.img_size, masks_dirname=args.masks_dirname,
                   resize_cache=args.resize_cache)
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False, **loader_kw,
    )

    # Carrega os pesos do melhor modelo treinado
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        best_pred_threshold = ckpt['best_pred_threshold']
        best_epoch = ckpt['epoch']

    if args.save_predictions:
        print("Gravando mapas de probabilidade de valid e test...")
        save_probability_maps(model, val_loader.dataset, device,
                              run_dir / "predictions" / "valid", args.batch_size)
        save_probability_maps(model, test_ds, device,
                              run_dir / "predictions" / "test", args.batch_size)

    test_loss, test_accum, n_test = run_epoch(
        model, test_loader, None, None, loss_fn, device, is_train=False
    )
    assert n_test == len(test_loader.dataset), \
        f"Test: esperado {len(test_loader.dataset)}, processado {n_test}"

    test_metrics = compute_epoch_metrics(test_accum, best_pred_threshold)
    test_metrics['loss'] = test_loss

    # Grid visual com threshold correto e métricas abaixo
    save_test_predictions_grid(
        model, test_loader, device, test_grid_path,
        pred_threshold=best_pred_threshold,
        test_metrics=test_metrics,
        best_epoch=best_epoch,
    )

    # CSV de métricas do teste por último: a existência dele marca o run como concluído
    save_test_metrics_csv(test_metrics, best_epoch, best_pred_threshold, run_dir)


if __name__ == "__main__":
    main()
