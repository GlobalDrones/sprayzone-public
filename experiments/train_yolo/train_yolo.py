import argparse
import gc
import json
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

from train.metrics import THRESHOLD_CANDIDATES, choose_best_threshold, compute_epoch_metrics
from train.plots import save_training_plots
from train.train import save_to_csv, save_test_metrics_csv, truncate_metrics_csv
from train_yolo.eval_utils import EvalSplit, evaluate_yolo_split
from train_yolo.plots_yolo import save_test_predictions_grid_yolo
from train_yolo.prepare_dataset import prepare_yolo_dataset

# Augmentações "por imagem" equivalentes às do pipeline ResNet (Albumentations):
# HorizontalFlip/VerticalFlip/ShiftScaleRotate/ColorJitter. Mosaic/mixup/copy_paste/
# erasing ficam sempre desligados (0.0) nos dois modos para manter a comparação
# apenas no eixo "augment on/off", sem introduzir composições multi-imagem que o
# baseline ResNet nunca viu. Veja train_yolo/README.md para a justificativa completa.
AUGMENT_ON = dict(
    mosaic=0.0, mixup=0.0, copy_paste=0.0, erasing=0.0, close_mosaic=0,
    fliplr=0.5, flipud=0.5, degrees=20.0, translate=0.0625, scale=0.10,
    shear=0.0, perspective=0.0, hsv_h=0.03, hsv_s=0.15, hsv_v=0.25,
)
AUGMENT_OFF = dict(
    mosaic=0.0, mixup=0.0, copy_paste=0.0, erasing=0.0, close_mosaic=0,
    fliplr=0.0, flipud=0.0, degrees=0.0, translate=0.0, scale=0.0,
    shear=0.0, perspective=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
)

# Tamanho da subamostra fixa do split de treino usada para a curva "train" por
# época (ver train_yolo/README.md — reavaliar as 776 imagens completas a cada
# época era proibitivo em CPU).
TRAIN_SUBSAMPLE_SIZE = 64

# Device padrão da nossa avaliação (por época e de teste). O default é CPU
# porque o modelo e o estado do trainer do ultralytics permanecem na GPU
# durante e depois do treino, e numa GPU de 8GB não há folga para uma segunda
# inferência simultânea. Em GPU com bastante VRAM (ex.: DGX/A100), passe
# `--eval-device 0` — a avaliação é ~80% do tempo de época em CPU.
# Ver train_yolo/README.md.
DEFAULT_EVAL_DEVICE = "cpu"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True,
                   help="Diretório do dataset com máscaras (ex: dataset-by-maps).")
    p.add_argument("--yolo-cache-dir", type=Path, default=None,
                   help="Onde cachear o dataset convertido p/ YOLO (default: <data>-yolo-cache).")
    p.add_argument("--output", type=Path, default=Path("yolo-results/no_buffer"))
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument("--seed", type=int, default=0,
                   help="Seed do Ultralytics (inicialização, ordem dos dados, augmentation). Padrão 0, o mesmo dos treinos anteriores.")
    p.add_argument("--model", type=str, default="yolov8n-seg.pt",
                   help="Checkpoint/config YOLO-seg do ultralytics (ex: yolov8n-seg.pt, yolo11s-seg.pt, yolo26m-seg.pt).")
    p.add_argument("--img-size", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-3,
                   help="lr0 do AdamW. 1e-4 (mesmo valor do ResNet) deixa a YOLO praticamente "
                        "sem aprender neste dataset — ver train_yolo/README.md.")
    p.add_argument("--optimizer", type=str, default="AdamW")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--eval-device", type=str, default=DEFAULT_EVAL_DEVICE,
                   help="Device da nossa avaliação de métricas (por época e de teste): 'cpu' (default, "
                        "seguro em GPU pequena) ou um índice CUDA como '0'. Em GPU com VRAM sobrando "
                        "use '0': a avaliação domina ~80%% do tempo de época quando roda em CPU.")
    p.add_argument(
        "--augment", action=argparse.BooleanOptionalAction, default=False,
        help="Ativa/desativa augmentation geométrico e fotométrico por imagem (mosaic/mixup seguem sempre off).",
    )
    p.add_argument("--patience", type=int, default=20,
                   help="Early stopping (mesmo critério do train/train.py: val_target_recall_cov60, "
                        "desempate por val_precision). 0 = desativado.")
    p.add_argument("--min-select-epoch", type=int, default=0,
                   help="Aquecimento: épocas antes desta não concorrem a melhor checkpoint nem contam "
                        "para a paciência (mesma regra do train/train.py). 0 = versão submetida.")
    p.add_argument("--force-relabel", action="store_true", default=False,
                   help="Força reconversão máscara→polígono mesmo se o cache parecer atualizado.")
    p.add_argument("--overwrite", action="store_true", default=False,
                   help="Remove um run existente com o mesmo nome antes de treinar.")
    p.add_argument("--masks-dirname", type=str, default="masks",
                   help="Pasta das máscaras dentro de cada split (ex.: masks_buffer, masks_no_buffer). "
                        "Use um --yolo-cache-dir distinto para cada variante.")
    p.add_argument("--resume", action="store_true", default=False,
                   help="Retoma um run interrompido a partir do last.pt do Ultralytics e do "
                        "callback_state.json do nosso critério.")
    return p.parse_args()


def build_callback(run_dir, csv_path, plots_path, model_label, train_subset, val_split, args, state):
    def on_model_save(trainer):
        epoch = trainer.epoch + 1

        # O modelo/otimizador do trainer continuam residentes na GPU durante o
        # callback (o treino não terminou, só está entre épocas) — numa GPU de
        # 8GB não sobra espaço para rodar inferência de um segundo modelo ao
        # mesmo tempo (testado: estoura CUDA OOM mesmo com conf alto e batch
        # pequeno). Daí o default `--eval-device cpu`; com VRAM sobrando
        # (DGX/A100) passe `--eval-device 0` e ganhe ~5x no tempo de época.
        #
        # Um YOLO() novo é construído a cada época a partir de `trainer.last`.
        # Chegamos a reaproveitar um único `eval_model` entre épocas trocando
        # os pesos via `.load()` para evitar reconstruir o objeto, mas
        # `.load()` faz uma transferência PARCIAL (estilo transfer-learning —
        # só ~87/153 módulos, mesmo com arquitetura idêntica) e deixava a
        # avaliação congelada em valores próximos de zero a partir da 2ª
        # época, mascarando qualquer aprendizado real. Construir do zero a
        # partir do arquivo LOCAL do checkpoint é praticamente instantâneo
        # (não baixa nada, não há cold start) — o custo alto que motivou a
        # tentativa de reaproveitamento vinha de outro problema (uma chamada
        # `predict()` por mini-lote, já corrigido pelo `stream=True` de uma
        # chamada só por split em `eval_utils.py`), não da criação do objeto.
        eval_model = YOLO(str(trainer.last))

        # O split de treino inteiro (776 imgs) é caro demais para reavaliar a
        # cada época; usamos uma subamostra fixa só para acompanhar uma curva
        # aproximada de "fit no treino". A curva que importa de fato (critério
        # de checkpoint/early stopping, comparável ao ResNet) é a de validação,
        # calculada no split completo. Ver train_yolo/README.md.
        train_acc, n_train = evaluate_yolo_split(
            eval_model, train_subset, args.eval_device, batch_size=args.batch_size,
            desc=f"[{run_dir.name}] ep{epoch} treino (amostra)",
        )
        val_acc, n_val = evaluate_yolo_split(
            eval_model, val_split, args.eval_device, batch_size=args.batch_size,
            desc=f"[{run_dir.name}] ep{epoch} validação",
        )
        assert n_train == len(train_subset) and n_val == len(val_split)

        best_pred_threshold = choose_best_threshold(val_acc, THRESHOLD_CANDIDATES)
        train_metrics = compute_epoch_metrics(train_acc, best_pred_threshold)
        val_metrics = compute_epoch_metrics(val_acc, best_pred_threshold)

        train_loss = float(sum(trainer.tloss.values())) if getattr(trainer, "tloss", None) else 0.0
        val_loss = float(sum(v for k, v in (trainer.metrics or {}).items()
                              if k.startswith("val/") and k.endswith("loss")))
        train_metrics['loss'] = train_loss
        val_metrics['loss'] = val_loss

        save_to_csv(epoch, best_pred_threshold, train_metrics, val_metrics, csv_path)
        save_training_plots(csv_path, plots_path, model_label)

        eligible = epoch >= args.min_select_epoch     # aquecimento, ver train/train.py
        is_better = eligible and (
            val_metrics['target_recall_cov60'] > state['best_recall_cov60'] or
            (val_metrics['target_recall_cov60'] == state['best_recall_cov60']
             and val_metrics['precision'] > state['best_precision'])
        )
        if not eligible:
            pass
        elif is_better:
            state['best_recall_cov60'] = val_metrics['target_recall_cov60']
            state['best_precision'] = val_metrics['precision']
            state['best_epoch'] = epoch
            state['no_improve'] = 0
            shutil.copy2(trainer.last, run_dir / "best_model.pt")
            (run_dir / "best_state.json").write_text(json.dumps({
                "epoch": epoch,
                "best_pred_threshold": best_pred_threshold,
                "val_target_recall_cov60": val_metrics['target_recall_cov60'],
                "val_precision": val_metrics['precision'],
            }, indent=2, ensure_ascii=False))
        else:
            state['no_improve'] += 1

        pat_str = f"{state['no_improve']}/{args.patience}" if args.patience > 0 else "off"
        print(
            f"  [ep {epoch}] loss={train_loss:.4f}  val_cov60={val_metrics['target_recall_cov60']:.4f}  "
            f"val_prec={val_metrics['precision']:.4f}  best=ep{state['best_epoch']}  pat={pat_str}"
        )

        if args.patience > 0 and state['no_improve'] >= args.patience:
            print(f"\n⏹ Early stopping na época {epoch}")
            trainer.stop = True

        # Estado do nosso critério, para --resume (o Ultralytics só guarda o dele).
        # O last.pt do Ultralytics é gravado antes deste callback; se o processo
        # cair no meio da avaliação, ele já está uma época à frente do nosso
        # estado. Por isso a retomada parte de uma cópia feita aqui, no fim.
        resume_ckpt = run_dir / "resume_last.pt"
        shutil.copy2(trainer.last, resume_ckpt.with_suffix(".pt.tmp"))
        resume_ckpt.with_suffix(".pt.tmp").replace(resume_ckpt)
        state_path = run_dir / "callback_state.json"
        tmp = state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({
            **state, "epoch": epoch, "ultralytics_last": str(resume_ckpt.resolve()),
            "training_done": bool(trainer.stop) or epoch >= args.epochs,
        }, indent=2))
        tmp.replace(state_path)

    return on_model_save


def main():
    args = parse_args()
    if args.epochs < 1:
        raise ValueError("--epochs deve ser maior que zero")

    device = "0" if torch.cuda.is_available() else "cpu"
    cache_dir = args.yolo_cache_dir or args.data.parent / f"{args.data.name}-yolo-cache"
    data_yaml = prepare_yolo_dataset(args.data, cache_dir, force=args.force_relabel,
                                     masks_dirname=args.masks_dirname)

    run_dir = args.output / args.run_name
    args.output.mkdir(parents=True, exist_ok=True)
    state_path = run_dir / "callback_state.json"
    resume_state = None
    if run_dir.exists():
        if args.resume and (run_dir / "test_metrics.csv").exists():
            print(f"{run_dir} já terminou (test_metrics.csv existe); nada a fazer.")
            return
        if args.resume and state_path.exists():
            resume_state = json.loads(state_path.read_text())
        elif args.overwrite or args.resume:
            # --resume sem estado salvo: a tentativa anterior caiu antes da 1ª época
            shutil.rmtree(run_dir)
        else:
            raise FileExistsError(
                f"A execução {run_dir} já existe; use outro --run-name, "
                "--overwrite, --resume, ou mova a pasta existente."
            )
    run_dir.mkdir(parents=True, exist_ok=True)

    csv_path = run_dir / "metrics.csv"
    plots_path = run_dir / "metrics.png"
    test_grid_path = run_dir / "test_predictions_grid.png"
    config_path = run_dir / "config.json"

    aug_params = AUGMENT_ON if args.augment else AUGMENT_OFF
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config["device"] = device
    config["augmentation_params"] = aug_params
    config["dropout"] = "não aplicável — ver train_yolo/README.md"
    if resume_state is None:
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)

    print(f"\n{'─'*52}")
    print(f"  Experimento : {args.run_name}")
    print(f"  Dataset     : {args.data} (máscaras: {args.masks_dirname})")
    print(f"  Modelo      : {args.model}")
    print(f"  Saída       : {run_dir}")
    print(f"  Device      : {device}")
    print(f"  Augmentation: {'ativado' if args.augment else 'desativado'}")
    print(f"  Early Stop  : {'patience=' + str(args.patience) if args.patience > 0 else 'desativado'}")
    print(f"  Épocas {args.epochs}  |  LR {args.lr}  |  Batch {args.batch_size}  |  Img {args.img_size}")
    print(f"{'─'*52}\n")

    train_split = EvalSplit(args.data, "train", args.img_size, masks_dirname=args.masks_dirname)
    train_subset = train_split.subsample(TRAIN_SUBSAMPLE_SIZE)
    val_split = EvalSplit(args.data, "valid", args.img_size, masks_dirname=args.masks_dirname)

    state = {"best_recall_cov60": 0.0, "best_precision": 0.0, "best_epoch": 0, "no_improve": 0}
    if resume_state is not None:
        state.update({k: resume_state[k] for k in state})
        truncate_metrics_csv(csv_path, resume_state["epoch"])
        print(f"Retomando {run_dir.name} depois da época {resume_state['epoch']} "
              f"(melhor época {state['best_epoch']}).")

    if resume_state is not None and resume_state.get("training_done"):
        print("Treino já tinha terminado; seguindo para o teste.")
    elif resume_state is not None:
        model = YOLO(resume_state["ultralytics_last"])
        model.add_callback(
            "on_model_save",
            build_callback(run_dir, csv_path, plots_path, args.model, train_subset, val_split, args, state),
        )
        model.train(resume=True)
    else:
        model = YOLO(args.model)
        model.add_callback(
            "on_model_save",
            build_callback(run_dir, csv_path, plots_path, args.model, train_subset, val_split, args, state),
        )
        model.train(
            data=str(data_yaml),
            epochs=args.epochs,
            imgsz=args.img_size,
            batch=args.batch_size,
            device=device,
            workers=args.workers,
            lr0=args.lr,
            optimizer=args.optimizer,
            patience=args.epochs + 1,  # early stop é controlado por nós via trainer.stop (critério igual ao ResNet)
            project=str(args.output),
            name=args.run_name,
            exist_ok=True,
            seed=args.seed,
            verbose=True,
            plots=True,
            **aug_params,
        )

    # =========================================================================
    # AVALIAÇÃO FINAL NO TEST SET (usando nosso próprio melhor checkpoint)
    # =========================================================================
    # A avaliação de teste usa o mesmo `--eval-device` da avaliação por época.
    # Atenção ao usar CPU numa GPU pequena: `model.train()` retornar NÃO
    # devolve a GPU — o trainer do ultralytics mantém referências vivas (EMA,
    # otimizador, scaler), e nem `del model` + `gc.collect()` + `empty_cache()`
    # liberaram o suficiente; numa GPU de 8GB a inferência de teste ainda
    # estourava `CUDA OutOfMemoryError` no `process_mask`. São só 151 imagens
    # (~1min40 em CPU), então o default seguro compensa.
    model = None
    gc.collect()
    torch.cuda.empty_cache()

    print("\nExecutando predições no conjunto de teste...")
    best_ckpt = run_dir / "best_model.pt"
    best_state = json.loads((run_dir / "best_state.json").read_text())
    best_epoch = best_state["epoch"]
    best_pred_threshold = best_state["best_pred_threshold"]

    test_split = EvalSplit(args.data, "test", args.img_size, masks_dirname=args.masks_dirname)
    test_model = YOLO(str(best_ckpt))

    test_acc, n_test = evaluate_yolo_split(
        test_model, test_split, args.eval_device, batch_size=args.batch_size, desc="Testando",
    )
    assert n_test == len(test_split)

    test_metrics = compute_epoch_metrics(test_acc, best_pred_threshold)
    test_metrics['loss'] = 0.0  # não há loss YOLO comparável fora do loop de treino

    save_test_metrics_csv(test_metrics, best_epoch, best_pred_threshold, run_dir)
    save_test_predictions_grid_yolo(
        test_model, test_split, args.eval_device, test_grid_path,
        pred_threshold=best_pred_threshold, test_metrics=test_metrics, best_epoch=best_epoch,
    )


if __name__ == "__main__":
    main()
