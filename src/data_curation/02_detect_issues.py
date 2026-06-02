"""02 — Deteccao de problemas.

Le o inventario e as anotacoes, entao flagueia:
  - bboxes com coordenadas fora da imagem (x<0, y<0, x>W, y>H)
  - bboxes com largura ou altura <= 0 (degeneradas)
  - bboxes onde x1>=x2 ou y1>=y2 (invertidas)
  - imagens duplicadas por MD5 (exatamente iguais)
  - imagens duplicadas por perceptual hash (pHash) — similares visualmente
  - imagens sem nenhuma anotacao

Saidas:
  data/interim/02_issues_bboxes.csv   (bbox a bbox com flag)
  data/interim/02_issues_images.csv   (imagem a imagem com sumario)
  data/interim/02_duplicate_groups.csv (grupos de duplicatas)
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import imagehash
import pandas as pd
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import RAW_DIR, INTERIM_DIR, parse_annotations


PHASH_THRESHOLD = 5  # distancia de Hamming para considerar duplicata perceptual


def main() -> None:
    inv_csv = INTERIM_DIR / "01_inventory.csv"
    if not inv_csv.exists():
        raise FileNotFoundError("Rode 01_inventory.py primeiro.")

    df = pd.read_csv(inv_csv)
    annotations = parse_annotations(RAW_DIR / "_annotations.txt")

    # ---- Problemas de bboxes -----------------------------------------------
    bbox_rows: list[dict] = []
    img_issues: dict[str, dict] = {}

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Bboxes"):
        fn = row["filename"]
        W, H = int(row["width"]), int(row["height"])
        boxes = annotations.get(fn, [])

        issues_per_img = {"filename": fn, "no_annotation": len(boxes) == 0,
                          "n_out_of_bounds": 0, "n_zero_area": 0, "n_inverted": 0}

        for i, (x1, y1, x2, y2, c) in enumerate(boxes):
            flags = []
            if x1 < 0 or y1 < 0 or x2 > W or y2 > H:
                flags.append("out_of_bounds")
                issues_per_img["n_out_of_bounds"] += 1
            if (x2 - x1) <= 0 or (y2 - y1) <= 0:
                flags.append("zero_or_neg_area")
                issues_per_img["n_zero_area"] += 1
            if x1 >= x2 or y1 >= y2:
                flags.append("inverted")
                issues_per_img["n_inverted"] += 1
            if flags:
                bbox_rows.append({
                    "filename": fn, "bbox_idx": i, "class_id": c,
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "img_w": W, "img_h": H, "flags": ";".join(flags),
                })

        img_issues[fn] = issues_per_img

    pd.DataFrame(bbox_rows).to_csv(INTERIM_DIR / "02_issues_bboxes.csv", index=False)
    pd.DataFrame(img_issues.values()).to_csv(INTERIM_DIR / "02_issues_images.csv", index=False)

    # ---- Duplicatas MD5 (binario exato) ------------------------------------
    md5_groups = df.groupby("md5")["filename"].apply(list)
    md5_dups = md5_groups[md5_groups.map(len) > 1]

    # ---- Duplicatas perceptual hash ----------------------------------------
    print("Calculando perceptual hashes (pHash)...")
    phashes: dict[str, imagehash.ImageHash] = {}
    for _, row in tqdm(df.iterrows(), total=len(df), desc="pHash"):
        try:
            with Image.open(row["path"]) as im:
                phashes[row["filename"]] = imagehash.phash(im)
        except Exception as e:
            print(f"[ERRO pHash {row['filename']}] {e}")

    # Agrupa por proximidade de pHash (union-find simples O(n^2) mas n=1391 e OK)
    items = list(phashes.items())
    parent = {fn: fn for fn, _ in items}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i in tqdm(range(len(items)), desc="pHash pairs"):
        fn_i, h_i = items[i]
        for j in range(i + 1, len(items)):
            fn_j, h_j = items[j]
            if h_i - h_j <= PHASH_THRESHOLD:
                union(fn_i, fn_j)

    groups = defaultdict(list)
    for fn in parent:
        groups[find(fn)].append(fn)
    phash_dups = {root: files for root, files in groups.items() if len(files) > 1}

    # ---- Salva relatorio de duplicatas -------------------------------------
    with open(INTERIM_DIR / "02_duplicate_groups.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["group_id", "type", "n_files", "files"])
        for i, (h, files) in enumerate(md5_dups.items()):
            w.writerow([f"md5_{i}", "md5_exact", len(files), ";".join(files)])
        for i, (root, files) in enumerate(phash_dups.items()):
            w.writerow([f"phash_{i}", f"phash_threshold_{PHASH_THRESHOLD}",
                        len(files), ";".join(sorted(files))])

    # ---- Resumo final ------------------------------------------------------
    n_bbox_issues = len(bbox_rows)
    n_imgs_no_anno = sum(1 for v in img_issues.values() if v["no_annotation"])
    print("\n========== RESUMO DE PROBLEMAS ==========")
    print(f"Imagens sem anotacao            : {n_imgs_no_anno}")
    print(f"Bboxes com algum problema       : {n_bbox_issues}")
    print(f"  - fora da imagem              : {sum(v['n_out_of_bounds'] for v in img_issues.values())}")
    print(f"  - area zero ou negativa       : {sum(v['n_zero_area'] for v in img_issues.values())}")
    print(f"  - coordenadas invertidas      : {sum(v['n_inverted'] for v in img_issues.values())}")
    print(f"Grupos de duplicatas MD5        : {len(md5_dups)}")
    print(f"Grupos de duplicatas pHash      : {len(phash_dups)}")
    print(f"\nRelatorios em {INTERIM_DIR}")


if __name__ == "__main__":
    main()
