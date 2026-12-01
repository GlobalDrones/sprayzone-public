"""Avaliação de modelos YOLO-seg com as mesmas métricas do pipeline ResNet
(train/metrics.py): dice, iou, precision/recall, target_recall_cov@k, etc.

Estratégia: as máscaras de instância previstas pela YOLO (probabilidades pós
sigmoid, já no espaço da imagem de entrada) são combinadas por máximo pixel a
pixel em um único mapa de probabilidade por imagem. Esse mapa é convertido de
volta para "logits" (inversa do sigmoid) para poder reutilizar
`accumulate_batch`/`choose_best_threshold`/`compute_epoch_metrics` sem
modificá-los — o threshold_candidates varrido nessas funções passa a
representar o limiar de probabilidade de máscara da YOLO.
"""
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

from train.dataset import POLYGON_SEPARATOR
from train.metrics import THRESHOLD_CANDIDATES, accumulate_batch, init_accumulator

EPS = 1e-6


class EvalSplit:
    """Carrega paths de imagens/máscaras e os polígonos-alvo originais
    (rótulos brutos do Roboflow, os mesmos usados no pipeline ResNet) de um
    split, para avaliação do modelo YOLO."""

    def __init__(self, data_dir: Path, split: str, img_size: int, masks_dirname: str = "masks"):
        split_dir = data_dir / split
        if not split_dir.exists() and split == "valid" and (data_dir / "val").exists():
            split_dir = data_dir / "val"

        self.img_paths = sorted((split_dir / "images").glob("*"))
        self.mask_paths = sorted((split_dir / masks_dirname).glob("*"))
        self.label_paths = sorted((split_dir / "labels").glob("*"))
        self.img_size = img_size

        assert len(self.img_paths) > 0, f"Nenhuma imagem encontrada em {split_dir / 'images'}"
        assert len(self.img_paths) == len(self.mask_paths), \
            f"[{split}] imagens ({len(self.img_paths)}) != máscaras ({len(self.mask_paths)})"
        assert len(self.img_paths) == len(self.label_paths), \
            f"[{split}] imagens ({len(self.img_paths)}) != labels ({len(self.label_paths)})"

        self.polys = []
        for label_path in tqdm(self.label_paths, desc=f"[{split}] carregando polígonos-alvo",
                                unit="img", leave=False):
            elements = []
            with open(label_path) as f:
                for line in f:
                    parts = line.strip().split()
                    if not parts:
                        continue
                    coords = [round(float(p) * (img_size - 1)) for p in parts[1:]]
                    elements.extend(coords)
                    elements.append(POLYGON_SEPARATOR)
            self.polys.append(np.array(elements, dtype=np.int32))

    def __len__(self):
        return len(self.img_paths)

    def load_gt_mask(self, idx: int) -> np.ndarray:
        mask = cv2.imread(str(self.mask_paths[idx]), cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
        return (mask > 0).astype(np.float32)

    def subsample(self, n: int, seed: int = 0) -> "EvalSplit":
        """Subamostra determinística (sem recarregar polígonos do disco), usada
        para acompanhar uma curva de treino aproximada por época sem pagar o
        custo de avaliar o split de treino inteiro a cada época."""
        import random

        idx = list(range(len(self)))
        random.Random(seed).shuffle(idx)
        idx = idx[:n]

        sub = EvalSplit.__new__(EvalSplit)
        sub.img_paths = [self.img_paths[i] for i in idx]
        sub.mask_paths = [self.mask_paths[i] for i in idx]
        sub.label_paths = [self.label_paths[i] for i in idx]
        sub.polys = [self.polys[i] for i in idx]
        sub.img_size = self.img_size
        return sub


def unletterbox(m: np.ndarray, orig_shape, img_size: int) -> np.ndarray:
    """Leva um mapa do espaço de entrada da YOLO (letterbox) para o espaço do
    GT: a imagem original esticada para img_size x img_size, como o
    SegDataset/EvalSplit fazem com a máscara.

    O ultralytics preserva a proporção da imagem e preenche o resto com
    padding. Em tile não quadrado, o mapa sai com o conteúdo numa faixa
    (512x160 sozinho; 512x512 com a faixa no meio quando o lote tem tiles
    quadrados). Antes desta função, a versão submetida comparava esse mapa
    direto com o GT esticado, desalinhado. O corte segue
    ultralytics.utils.ops.scale_masks. Vizinho mais próximo para manter o mapa
    binário (ou os níveis de score) sem interpolar."""
    mh, mw = m.shape[:2]
    h0, w0 = orig_shape[:2]
    if (mh, mw) == (img_size, img_size) and h0 == w0:
        return m
    gain = min(mh / h0, mw / w0)
    pad_w = (mw - round(w0 * gain)) / 2
    pad_h = (mh - round(h0 * gain)) / 2
    top, left = round(pad_h - 0.1), round(pad_w - 0.1)
    bottom, right = mh - round(pad_h + 0.1), mw - round(pad_w + 0.1)
    m = m[top:bottom, left:right]
    return cv2.resize(m, (img_size, img_size), interpolation=cv2.INTER_NEAREST)


def instance_score_map(res, img_size: int) -> np.ndarray:
    """Mapa em que cada pixel vale o maior score entre as instâncias que o
    cobrem (0 onde não há instância), já no espaço do GT. Como o filtro de conf
    só descarta instâncias, `score_map >= conf` é exatamente a união das
    máscaras com score >= conf."""
    if res.masks is None or len(res.masks.data) == 0:
        return np.zeros((img_size, img_size), np.float32)
    mdata = res.masks.data.detach().cpu().numpy() > 0.5
    scores = res.boxes.conf.detach().cpu().numpy().astype(np.float32)
    smap = np.zeros(mdata.shape[1:], np.float32)
    for m, s in zip(mdata, scores):
        np.maximum(smap, m * s, out=smap)
    return unletterbox(smap, res.orig_shape, img_size)


# Limite de instâncias por tile. Na versão submetida era 100, o que cortava as
# detecções de menor score da YOLO sem buffer no Map C (mediana de 170 a 187
# detecções por tile de teste no conf escolhido; ver DIVERGENCIA_YOLO_MAX_DET.md).
# Com 1000, nenhum tile satura no conf escolhido (máximo observado: 846).
MAX_DET = 1000


def predict_kwargs(img_size: int, device, conf: float) -> dict:
    """Protocolo único de inferência da YOLO na revisão (avaliação por época,
    varredura de conf, figuras). Uma imagem por lote e letterbox sempre
    quadrado (rect=False): na versão submetida, o lote de 4 com tiles de
    formatos diferentes mudava a entrada do tile não quadrado conforme os
    vizinhos de lote, e lotes maiores que 1 mudam as predições por ruído
    numérico da GPU. Assim a predição de cada tile só depende dele."""
    return dict(imgsz=img_size, device=device, conf=conf, iou=0.6, max_det=MAX_DET,
                batch=1, rect=False, verbose=False)


def predict_each(model, img_paths, img_size: int, device, conf: float):
    """Uma chamada de predict por caminho de imagem. Passar a lista inteira
    faz o ultralytics decodificar o split todo em memória antes de começar
    (LoadPilAndNumpy, ~50 s na validação do fold C) e entregá-lo como um lote
    só, ignorando `batch`. O predictor é reaproveitado entre chamadas."""
    kw = predict_kwargs(img_size, device, conf)
    for p in img_paths:
        yield model.predict(str(p), **kw)[0]


def _mask_to_prob(res, img_size):
    """União das máscaras de instância (já filtradas pelo conf do predict),
    binária, no espaço do GT."""
    return (instance_score_map(res, img_size) > 0).astype(np.float32)


def evaluate_yolo_split(model, split_data: EvalSplit, device, batch_size=8, desc="Avaliando"):
    """Reproduz a lógica de `run_epoch` do train/train.py, mas usando previsões
    da YOLO em vez de um forward do modelo ResNet.

    Usa uma única chamada `model.predict(..., stream=True)` para todo o split
    (em vez de uma chamada por mini-lote): isso evita recriar o predictor do
    ultralytics a cada lote, o que domina o tempo de avaliação por época.
    """
    accumulator = init_accumulator(THRESHOLD_CANDIDATES)
    n = len(split_data)
    # Tensores do accumulate_batch (mapas de prob. já reduzidos, pequenos) podem
    # ficar na GPU mesmo quando a predição da YOLO roda em "cpu" (ver chamada
    # abaixo) — não competem por memória com o modelo em si.
    torch_device = "cuda" if torch.cuda.is_available() else "cpu"
    img_size = split_data.img_size

    # conf baixo o bastante para não descartar detecções fracas antes da nossa
    # própria varredura de limiar de máscara, mas não 0.001: com conf tão perto de
    # zero o decode de máscara roda para milhares de candidatos por imagem antes do
    # NMS, o que foi o que estourou a VRAM de 8GB durante o callback de treino (o
    # modelo/otimizador do trainer ainda residem na GPU nesse ponto). Lote de
    # predição 1 (ver predict_kwargs); o --batch-size só controla o agrupamento
    # para accumulate_batch.
    results_iter = predict_each(model, split_data.img_paths, img_size, device, conf=0.05)

    buf_probs, buf_masks, buf_polys = [], [], []

    def flush():
        with torch.no_grad():
            probs_t = torch.from_numpy(np.stack(buf_probs)).unsqueeze(1).to(torch_device).clamp(EPS, 1 - EPS)
            logits_t = torch.log(probs_t / (1 - probs_t))
            masks_t = torch.from_numpy(np.stack(buf_masks)).unsqueeze(1).to(torch_device)
            accumulate_batch(logits_t, masks_t, list(buf_polys), accumulator, THRESHOLD_CANDIDATES)
        buf_probs.clear()
        buf_masks.clear()
        buf_polys.clear()

    for i, res in enumerate(tqdm(results_iter, total=n, desc=desc, unit="img", leave=False)):
        buf_probs.append(_mask_to_prob(res, img_size))
        buf_masks.append(split_data.load_gt_mask(i))
        buf_polys.append(split_data.polys[i])
        if len(buf_probs) == batch_size:
            flush()
    if buf_probs:
        flush()

    return accumulator, n
