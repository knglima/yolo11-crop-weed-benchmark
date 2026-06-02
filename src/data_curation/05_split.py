"""05 — Split estratificado 70/15/15 e geracao do configs/data.yaml.

Estrategia de estratificacao:
  Cada imagem recebe um "bucket" baseado na presenca de crop/weed:
    00 = nenhuma classe (background)
    01 = so weed
    10 = so crop
    11 = crop + weed
  Fazemos split por bucket usando sklearn.train_test_split com seed=42 para
  garantir distribuicao parecida nas 3 partes.

Depois, copia (ou linka) as imagens e os labels para:
  data/processed/images/{train,val,test}/
  data/processed/labels/{train,val,test}/

Imagens sem label (background) sao copiadas mesmo assim — YOLO11 aceita e
usa para reduzir falsos positivos.

Saidas:
  configs/data.yaml
  data/interim/05_split_report.csv
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (BINARY_CLASSES, CONFIGS_DIR, INTERIM_DIR, PROCESSED_DIR,
                     RAW_DIR)

SEED = 42
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15


def bucket_for(label_path: Path) -> str:
    """Retorna '00', '01', '10' ou '11' conforme presenca de crop/weed."""
    if not label_path.exists():
        return "00"
    has_crop = False
    has_weed = False
    for line in label_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        cid = int(line.split()[0])
        if cid == 0:
            has_crop = True
        elif cid == 1:
            has_weed = True
    return f"{int(has_crop)}{int(has_weed)}"


def split_bucket(items: list[str]) -> tuple[list[str], list[str], list[str]]:
    """Divide uma lista em train/val/test nas proporcoes globais."""
    if len(items) == 0:
        return [], [], []
    if len(items) == 1:
        return items, [], []
    if len(items) == 2:
        return [items[0]], [items[1]], []

    train, rest = train_test_split(items, train_size=TRAIN_FRAC, random_state=SEED)
    if len(rest) < 2:
        return train, rest, []
    val_frac_of_rest = VAL_FRAC / (VAL_FRAC + TEST_FRAC)
    val, test = train_test_split(rest, train_size=val_frac_of_rest, random_state=SEED)
    return train, val, test


def main() -> None:
    labels_dir = INTERIM_DIR / "labels_yolo"
    if not labels_dir.exists():
        raise FileNotFoundError("Rode 04_convert_to_yolo.py primeiro.")

    # Mapeia cada imagem .jpg para o bucket
    imgs = sorted(RAW_DIR.glob("*.jpg"))
    img_bucket: dict[str, str] = {}
    for img in imgs:
        lbl = labels_dir / (img.stem + ".txt")
        img_bucket[img.name] = bucket_for(lbl)

    # Agrupa por bucket
    buckets: dict[str, list[str]] = {"00": [], "01": [], "10": [], "11": []}
    for fn, b in img_bucket.items():
        buckets[b].append(fn)
    for b in buckets:
        buckets[b].sort()  # determinismo

    print("========== DISTRIBUICAO POR BUCKET ==========")
    labels = {"00": "background", "01": "so weed", "10": "so crop", "11": "crop+weed"}
    for b, items in buckets.items():
        print(f"  [{b}] {labels[b]:<12}: {len(items)} imagens")
    print(f"  TOTAL: {sum(len(v) for v in buckets.values())}")

    # Split estratificado por bucket
    train_files, val_files, test_files = [], [], []
    for b, items in buckets.items():
        tr, va, te = split_bucket(items)
        train_files += tr
        val_files += va
        test_files += te

    print("\n========== TAMANHOS DOS SPLITS ==========")
    print(f"  train: {len(train_files)} ({100*len(train_files)/len(imgs):.1f}%)")
    print(f"  val  : {len(val_files)} ({100*len(val_files)/len(imgs):.1f}%)")
    print(f"  test : {len(test_files)} ({100*len(test_files)/len(imgs):.1f}%)")

    # Limpa pastas de saida
    for split in ("train", "val", "test"):
        for kind in ("images", "labels"):
            d = PROCESSED_DIR / kind / split
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)

    split_map = {"train": train_files, "val": val_files, "test": test_files}
    report_rows = []

    # Copia arquivos
    for split, files in split_map.items():
        for fn in tqdm(files, desc=f"Copiando {split}"):
            src_img = RAW_DIR / fn
            dst_img = PROCESSED_DIR / "images" / split / fn
            shutil.copy2(src_img, dst_img)

            src_lbl = labels_dir / (Path(fn).stem + ".txt")
            has_label = src_lbl.exists()
            if has_label:
                dst_lbl = PROCESSED_DIR / "labels" / split / (Path(fn).stem + ".txt")
                shutil.copy2(src_lbl, dst_lbl)

            report_rows.append({"filename": fn, "split": split,
                                "bucket": img_bucket[fn], "has_label": has_label})

    pd.DataFrame(report_rows).to_csv(INTERIM_DIR / "05_split_report.csv", index=False)

    # Gera data.yaml
    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
    data_yaml = {
        "path": str(PROCESSED_DIR.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(BINARY_CLASSES),
        "names": BINARY_CLASSES,
    }
    with open(CONFIGS_DIR / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False, allow_unicode=True)

    print(f"\nConfig YOLO salvo em: {CONFIGS_DIR / 'data.yaml'}")
    print(f"Relatorio do split em: {INTERIM_DIR / '05_split_report.csv'}")


if __name__ == "__main__":
    main()
