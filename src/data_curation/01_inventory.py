"""01 — Inventario do dataset.

Le todas as imagens de data/raw/WEED6C-original e gera um CSV com:
  - filename, path
  - width, height
  - md5 hash (para deteccao de duplicatas binarias exatas)
  - n_bboxes_total, n_bboxes_class_<id> (6 colunas, uma por classe original)
  - annotation_format (sempre "roboflow_xyxy_abs" neste dataset)

Saida: data/interim/01_inventory.csv
"""
from __future__ import annotations

import csv
import hashlib
import sys
from collections import Counter
from pathlib import Path

from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import RAW_DIR, INTERIM_DIR, ORIGINAL_CLASSES, parse_annotations


def md5_of_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = INTERIM_DIR / "01_inventory.csv"

    anno_file = RAW_DIR / "_annotations.txt"
    if not anno_file.exists():
        raise FileNotFoundError(f"Anotacoes nao encontradas: {anno_file}")

    annotations = parse_annotations(anno_file)
    images = sorted(RAW_DIR.glob("*.jpg"))
    print(f"Imagens encontradas: {len(images)}")
    print(f"Imagens com linha em _annotations.txt: {len(annotations)}")

    header = ["filename", "path", "width", "height", "md5",
              "n_bboxes_total"] + [f"n_class_{i}_{c}" for i, c in enumerate(ORIGINAL_CLASSES)]

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        for img_path in tqdm(images, desc="Inventario"):
            try:
                with Image.open(img_path) as im:
                    w, h = im.size
            except Exception as e:
                print(f"[ERRO ao ler {img_path.name}] {e}")
                continue

            md5 = md5_of_file(img_path)
            boxes = annotations.get(img_path.name, [])
            per_class = Counter(b[4] for b in boxes)

            row = [img_path.name, str(img_path), w, h, md5, len(boxes)]
            row += [per_class.get(i, 0) for i in range(len(ORIGINAL_CLASSES))]
            writer.writerow(row)

    print(f"\nInventario salvo em: {out_csv}")


if __name__ == "__main__":
    main()
