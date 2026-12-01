#!/usr/bin/env python3
"""Monta os três folds da rotação de mapas (teste em A, em B e em C) e gera as
máscaras com e sem buffer, cada uma na sua pasta.

Entrada:
  --tiles-csv   tiles_mapa_split.csv (uma linha por tile: nome_roboflow, mapa,
                split do artigo), reconstruído do dataset-reverse.
  --source      dataset da versão submetida (train/valid/test com images e
                labels), de onde vêm imagens e rótulos.

Correções de mapa (revisão COMPAG-D-26-10041, tarefa 01):
  - valid/img_0079_png.rf.4ef966aa...: atribuído ao Map B no artigo, é do Map A
    (GSD nativa do A, 1,07 cm/px, e contínuo aos tiles vizinhos do A).
  - test/img_0028_png.rf.5f7cee2a...: tile quase todo sem imagem, sem
    polígonos, da área do Map B, que caiu no teste do Map C. Removido.

Regra dos folds:
  - test_C: o split da versão submetida (train e valid de A + B), sem o
    img_0028. O sorteio não é refeito, para que as seeds novas continuem
    comparáveis aos runs do artigo (Tabela 2 e YOLO). O img_0079 segue na
    validação, que junta A e B, então a correção não muda nada aqui.
  - test_A e test_B: a regra do make_splits.py (dataset-reverse): o mapa de
    teste inteiro no teste; os outros dois, cada um embaralhado por um único
    random.Random(42) na ordem A, B, C, com
    round(0,85 n) para treino e o resto para validação.

Saída (--output):
  pool/{images,labels}            links simbólicos para --source
  pool/{masks_buffer,masks_no_buffer}  máscaras na resolução nativa
  test_{A,B,C}/{train,valid,test}/{images,labels,masks_buffer,masks_no_buffer}
                                  links simbólicos para pool/
  folds.csv                       tile, mapa, fold, split
  contagens.md                    contagem por mapa e por fold
"""
import argparse
import csv
import os
import random
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import cv2

from create_masks import create_spray_zone_buffer

MAP_DIR_ORDER = ["A", "B", "C"]   # ordem em que os mapas são embaralhados
REASSIGN = {"img_0079_png.rf.4ef966aa1abb563259618bf56927cffc.jpg": "A"}
REMOVE = {"img_0028_png.rf.5f7cee2afd92e21e299a5e621049bd25.jpg"}
RADIUS_CM = 150
TRAIN_RATIO = 0.85
SEED = 42
MASK_VARIANTS = {"masks_buffer": "polygon_buffer", "masks_no_buffer": "no_buffer"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tiles-csv", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--processes", type=int, default=8)
    return p.parse_args()


def split_rule(tiles_by_map: dict[str, list[str]], test_map: str) -> dict[str, str]:
    """Reproduz o make_splits.py para um mapa de teste qualquer."""
    out = {name: "test" for name in sorted(tiles_by_map[test_map])}
    rng = random.Random(SEED)
    for m in MAP_DIR_ORDER:
        if m == test_map:
            continue
        stems = sorted(Path(n).stem for n in tiles_by_map[m])
        rng.shuffle(stems)
        n_train = round(len(stems) * TRAIN_RATIO)
        for s in stems[:n_train]:
            out[s + ".jpg"] = "train"
        for s in stems[n_train:]:
            out[s + ".jpg"] = "valid"
    return out


def make_mask(job):
    img, lab, out, mode = job
    if out.exists():
        return
    cv2.setNumThreads(1)
    mask = create_spray_zone_buffer(img, lab, RADIUS_CM, mode=mode)
    tmp = out.with_name(out.stem + ".tmp.png")
    cv2.imwrite(str(tmp), mask)
    os.replace(tmp, out)


def link(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        if dst.resolve() == src.resolve():
            return
        dst.unlink()
    dst.symlink_to(os.path.relpath(src, dst.parent))


def main():
    args = parse_args()
    rows = list(csv.DictReader(open(args.tiles_csv, encoding="utf-8")))
    assert len(rows) == 1063, len(rows)

    tiles = {}
    for r in rows:
        name = r["nome_roboflow"]
        if name in REMOVE:
            continue
        tiles[name] = {"map": REASSIGN.get(name, r["mapa"]), "paper_split": r["split"]}
    assert set(REASSIGN) <= set(tiles) and not (REMOVE & set(tiles))

    pool = args.output / "pool"
    jobs = []
    for name, t in tiles.items():
        stem = Path(name).stem
        img_src = args.source / t["paper_split"] / "images" / name
        lab_src = args.source / t["paper_split"] / "labels" / f"{stem}.txt"
        assert img_src.exists() and lab_src.exists(), name
        link(img_src, pool / "images" / name)
        link(lab_src, pool / "labels" / f"{stem}.txt")
        for variant, mode in MASK_VARIANTS.items():
            (pool / variant).mkdir(parents=True, exist_ok=True)
            jobs.append((img_src, lab_src, pool / variant / f"{stem}.png", mode))

    print(f"{len(tiles)} tiles; gerando {sum(not j[2].exists() for j in jobs)} máscaras "
          f"com {args.processes} processos...")
    with Pool(processes=args.processes) as p:
        for i, _ in enumerate(p.imap_unordered(make_mask, jobs, chunksize=4), 1):
            if i % 200 == 0:
                print(f"  {i}/{len(jobs)}")

    by_map = {m: [n for n, t in tiles.items() if t["map"] == m] for m in MAP_DIR_ORDER}
    folds = {
        "test_C": {n: ("test" if t["map"] == "C" else t["paper_split"]) for n, t in tiles.items()},
        "test_A": split_rule(by_map, "A"),
        "test_B": split_rule(by_map, "B"),
    }
    # No fold C, a validação junta A e B; o img_0079 (agora A) continua nela.
    assert all(folds["test_C"][n] == "test" for n in by_map["C"])

    fold_rows = []
    for fold, assign in folds.items():
        assert set(assign) == set(tiles), fold
        fold_dir = args.output / fold
        for name, split in assign.items():
            stem = Path(name).stem
            link(pool / "images" / name, fold_dir / split / "images" / name)
            link(pool / "labels" / f"{stem}.txt", fold_dir / split / "labels" / f"{stem}.txt")
            for variant in MASK_VARIANTS:
                link(pool / variant / f"{stem}.png", fold_dir / split / variant / f"{stem}.png")
            fold_rows.append({"tile": name, "mapa": tiles[name]["map"], "fold": fold, "split": split})

    with open(args.output / "folds.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["tile", "mapa", "fold", "split"])
        w.writeheader()
        w.writerows(sorted(fold_rows, key=lambda r: (r["fold"], r["split"], r["tile"])))

    n_polys = {}
    for name in tiles:
        lab = pool / "labels" / f"{Path(name).stem}.txt"
        n_polys[name] = sum(1 for l in lab.read_text().splitlines() if l.strip())

    lines = ["# Contagens dos folds", "",
             "Gerado por `make_folds.py`. img_0079 (.4ef966aa) no Map A; img_0028 (.5f7cee2a) removido.", "",
             "## Por mapa", "", "| Mapa | Tiles | Sem polígono | Polígonos |", "| --- | --- | --- | --- |"]
    for m in MAP_DIR_ORDER:
        ns = by_map[m]
        lines.append(f"| {m} | {len(ns)} | {sum(n_polys[n] == 0 for n in ns)} | {sum(n_polys[n] for n in ns)} |")
    lines.append(f"| Total | {len(tiles)} | {sum(v == 0 for v in n_polys.values())} | {sum(n_polys.values())} |")
    lines += ["", "## Por fold", "", "| Fold | Split | Tiles | A | B | C | Sem polígono | Polígonos |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for fold, assign in folds.items():
        for split in ("train", "valid", "test"):
            ns = [n for n, s in assign.items() if s == split]
            c = Counter(tiles[n]["map"] for n in ns)
            lines.append(f"| {fold} | {split} | {len(ns)} | {c['A']} | {c['B']} | {c['C']} | "
                         f"{sum(n_polys[n] == 0 for n in ns)} | {sum(n_polys[n] for n in ns)} |")
    (args.output / "contagens.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
