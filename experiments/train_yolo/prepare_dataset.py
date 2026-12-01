"""Conversão de máscaras binárias em polígonos YOLO (segmentação) via OpenCV.

As máscaras em `dataset-by-maps/<split>/masks` são a fonte da verdade (hoje sem
buffer; no futuro com buffer). Este módulo varre cada máscara com
`cv2.findContours`, simplifica os contornos com `cv2.approxPolyDP` e escreve
labels no formato YOLO-seg (`classe x1 y1 x2 y2 ...` normalizado em [0,1]).

O resultado é cacheado por mtime: se a máscara de origem for regenerada (ex.:
ao trocar de no-buffer para buffer), o label correspondente é detectado como
desatualizado e reconvertido automaticamente na próxima chamada.
"""
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

MIN_CONTOUR_POINTS = 3
APPROX_EPSILON_FRAC = 0.002
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".tif", ".tiff")


def _mask_to_yolo_lines(mask_bin: np.ndarray) -> list[str]:
    h, w = mask_bin.shape[:2]
    contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lines = []
    for contour in contours:
        if cv2.contourArea(contour) <= 0:
            continue
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, APPROX_EPSILON_FRAC * peri, True)
        if len(approx) < MIN_CONTOUR_POINTS:
            approx = contour
            if len(approx) < MIN_CONTOUR_POINTS:
                continue
        coords = approx.reshape(-1, 2).astype(np.float64)
        coords[:, 0] = np.clip(coords[:, 0] / w, 0.0, 1.0)
        coords[:, 1] = np.clip(coords[:, 1] / h, 0.0, 1.0)
        flat = " ".join(f"{v:.6f}" for v in coords.flatten())
        lines.append(f"0 {flat}")
    return lines


def _resolve_split_dir(data_dir: Path, split: str) -> Path:
    split_dir = data_dir / split
    if not split_dir.exists() and split == "valid" and (data_dir / "val").exists():
        split_dir = data_dir / "val"
    return split_dir


def prepare_yolo_dataset(src_data_dir: Path, cache_dir: Path, force: bool = False,
                         masks_dirname: str = "masks") -> Path:
    """Gera (com cache incremental) um dataset YOLO a partir das máscaras e
    retorna o caminho do `data.yaml` pronto para `ultralytics`.

    As imagens são symlinkadas (sem cópia) para o dataset de origem; apenas os
    labels são gerados a partir das máscaras.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)

    for split in ("train", "valid", "test"):
        src_split = _resolve_split_dir(src_data_dir, split)
        images_dir = src_split / "images"
        masks_dir = src_split / masks_dirname
        assert images_dir.exists(), f"Não encontrado: {images_dir}"
        assert masks_dir.exists(), f"Não encontrado: {masks_dir}"

        dst_images = cache_dir / split / "images"
        dst_labels = cache_dir / split / "labels"
        dst_images.mkdir(parents=True, exist_ok=True)
        dst_labels.mkdir(parents=True, exist_ok=True)

        mask_paths = sorted(masks_dir.glob("*"))
        n_written, n_cached = 0, 0
        for mask_path in tqdm(mask_paths, desc=f"[{split}] máscara → polígono YOLO (OpenCV)", unit="img"):
            stem = mask_path.stem
            image_path = next(
                (images_dir / f"{stem}{suf}" for suf in IMAGE_SUFFIXES if (images_dir / f"{stem}{suf}").exists()),
                None,
            )
            if image_path is None:
                continue

            img_link = dst_images / image_path.name
            if not img_link.exists():
                img_link.symlink_to(image_path.resolve())

            label_path = dst_labels / f"{stem}.txt"
            if label_path.exists() and not force and label_path.stat().st_mtime >= mask_path.stat().st_mtime:
                n_cached += 1
                continue

            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                continue
            _, mask_bin = cv2.threshold(mask, 0, 255, cv2.THRESH_BINARY)
            lines = _mask_to_yolo_lines(mask_bin)
            label_path.write_text("\n".join(lines) + ("\n" if lines else ""))
            n_written += 1

        print(f"[{split}] labels YOLO: {n_written} gerados, {n_cached} reaproveitados do cache.")

    data_yaml = cache_dir / "data.yaml"
    data_yaml.write_text(
        f"path: {cache_dir.resolve()}\n"
        "train: train/images\n"
        "val: valid/images\n"
        "test: test/images\n"
        "nc: 1\n"
        "names: ['daninha']\n"
    )
    return data_yaml
