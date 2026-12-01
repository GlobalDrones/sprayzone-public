import os
from pathlib import Path
from PIL import Image
import albumentations as A
import cv2
import torch
from torch.utils.data import Dataset, default_collate
from torchvision import transforms

from dataclasses import dataclass
import numpy as np
from tqdm import tqdm

POLYGON_SEPARATOR = np.iinfo(np.int32).min

@dataclass
class Polygon:
    points: list[float]


def decompact_poly_fom_np(poly_np):
    polys = []
    points = []
    for point in poly_np:
        point = int(point)
        if point != POLYGON_SEPARATOR:
            points.append(point)
        elif points:
            polys.append(Polygon(points=points))
            points = []

    if points:
        polys.append(Polygon(points=points))
    return polys


def collate_seg_batch(batch):
    imgs, masks, polys = zip(*batch)
    return default_collate(imgs), default_collate(masks), polys






class SegDataset(Dataset):
    def __init__(self, data_dir: Path, split: str, img_size: int, augment: bool = False,
                 masks_dirname: str = "masks", resize_cache: Path | None = None):
        split_dir = data_dir / split
        if not split_dir.exists():
            if split == "valid" and (data_dir / "val").exists():
                split_dir = data_dir / "val"
            elif split == "val" and (data_dir / "valid").exists():
                split_dir = data_dir / "valid"

        self.img_paths  = sorted((split_dir / "images").glob("*"))
        self.mask_paths = sorted((split_dir / masks_dirname).glob("*"))
        self.labels_paths = sorted((split_dir / "labels").glob("*"))
        # Imagem, máscara e rótulo são pareados pela ordem; confere pelo nome.
        for a, b, c in zip(self.img_paths, self.mask_paths, self.labels_paths):
            assert a.stem == b.stem == c.stem, f"[{split}] pares fora de ordem: {a.name}, {b.name}, {c.name}"
        self.augment = augment
        self.img_size = img_size
        self.masks_dirname = masks_dirname
        self.resize_cache = Path(resize_cache) if resize_cache else None

        assert len(self.img_paths) > 0, \
            f"Nenhuma imagem encontrada em {split_dir / 'images'}"
        assert len(self.img_paths) == len(self.mask_paths), \
            f"[{split}] imagens ({len(self.img_paths)}) ≠ máscaras ({len(self.mask_paths)})"
        assert len(self.img_paths) == len(self.labels_paths), \
            f"[{split}] imagens ({len(self.img_paths)}) ≠ labels ({len(self.labels_paths)})"


        self.img_tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])
        self.augment_tf = A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.ShiftScaleRotate(
                    shift_limit=0.0625,
                    scale_limit=0.10,
                    rotate_limit=20,
                    border_mode=cv2.BORDER_CONSTANT,
                    fill=0,
                    fill_mask=0,
                    p=0.5,
                ),
                A.RandomResizedCrop(
                    size=(img_size, img_size),
                    scale=(0.6, 1.0),
                    ratio=(0.9, 1.1),
                    p=0.3,
                ),
                A.ColorJitter(
                    brightness=0.25,
                    contrast=0.20,
                    saturation=0.15,
                    hue=0.03,
                    p=0.8,
                ),
                A.GaussianBlur(blur_limit=(3, 5), sigma_limit=(0.1, 1.5), p=0.2),
            ],
            keypoint_params=A.KeypointParams(format="xy", remove_invisible=False),
        )
        
        labels = []

        for label_path in tqdm(self.labels_paths):
            image_elements = []
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if not parts:
                        continue

                    # YOLO segmentation stores normalized x/y coordinates.
                    coords = [round(float(p) * (img_size - 1)) for p in parts[1:]]

                    image_elements.extend(coords)
                    image_elements.append(POLYGON_SEPARATOR)
            labels.append(np.array(image_elements, dtype=np.int32))

        self.labels_polys = labels





        print(f"Images len: {len(self.img_paths)}")
        print(f"Masks len: {len(self.mask_paths)}")
        print(f"Labels len: {len(self.labels_paths)}")

    def __len__(self):
        return len(self.img_paths)

    def _load_resized(self, path: Path, kind: str, mode: str, resample) -> np.ndarray:
        """Abre e redimensiona para img_size. Com resize_cache, guarda o
        resultado em PNG (sem perda) e o reaproveita: a entrada da rede é a
        mesma, sem decodificar o JPEG de 2,5–4,7 mil px a cada época."""
        cached = None
        if self.resize_cache is not None:
            cached = self.resize_cache / str(self.img_size) / kind / f"{path.stem}.png"
            if cached.exists():
                return np.asarray(Image.open(cached))
        arr = np.asarray(Image.open(path).convert(mode).resize(
            (self.img_size, self.img_size), resample))
        if cached is not None:
            cached.parent.mkdir(parents=True, exist_ok=True)
            tmp = cached.with_name(f"{cached.stem}.{os.getpid()}.tmp.png")
            Image.fromarray(arr).save(tmp)
            os.replace(tmp, cached)
        return arr

    def __getitem__(self, idx):
        img = self._load_resized(self.img_paths[idx], "images", "RGB", Image.Resampling.BILINEAR)
        mask = self._load_resized(self.mask_paths[idx], self.masks_dirname, "L", Image.Resampling.NEAREST)
        polys = self.labels_polys[idx]

        if self.augment:
            polygons = decompact_poly_fom_np(polys)
            point_counts = [len(poly.points) // 2 for poly in polygons]
            keypoints = [
                tuple(poly.points[i:i + 2])
                for poly in polygons
                for i in range(0, len(poly.points), 2)
            ]
            transformed = self.augment_tf(
                image=img,
                mask=mask,
                keypoints=keypoints,
            )
            img, mask = transformed["image"], transformed["mask"]

            polys, offset = [], 0
            for point_count in point_counts:
                points = transformed["keypoints"][offset:offset + point_count]
                polys.extend(round(coord) for point in points for coord in point)
                polys.append(POLYGON_SEPARATOR)
                offset += point_count
            polys = np.asarray(polys, dtype=np.int32)

        mask_t = (transforms.ToTensor()(mask) > 0).float()

        return self.img_tf(img), mask_t, polys
