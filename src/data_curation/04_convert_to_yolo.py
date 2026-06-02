"""04 — Conversao do formato Roboflow xyxy-absoluto para YOLO cx,cy,w,h normalizado.

Entrada: data/interim/_annotations_binary.txt  (ja com classes 0/1)
         data/interim/01_inventory.csv         (para pegar as dimensoes sem reabrir imagens)

Saida: data/interim/labels_yolo/<filename>.txt  (um arquivo por imagem)
       data/interim/04_conversion_report.csv

Cada linha do label YOLO: "class cx cy w h" com valores [0,1].
Bboxes com coordenadas fora da imagem sao CLAMPADAS para as bordas antes de
normalizar (conservador, nao descarta a bbox). Bboxes com area <= 0 apos o
clamp sao ignoradas e reportadas.
Imagens sem nenhuma bbox valida NAO geram arquivo de label (sao background).
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import INTERIM_DIR, parse_annotations


def main() -> None:
    anno_file = INTERIM_DIR / "_annotations_binary.txt"
    inv_file = INTERIM_DIR / "01_inventory.csv"
    if not anno_file.exists():
        raise FileNotFoundError("Rode 03_normalize_classes.py primeiro.")
    if not inv_file.exists():
        raise FileNotFoundError("Rode 01_inventory.py primeiro.")

    out_dir = INTERIM_DIR / "labels_yolo"
    out_dir.mkdir(parents=True, exist_ok=True)

    sizes = pd.read_csv(inv_file).set_index("filename")[["width", "height"]].to_dict("index")
    annotations = parse_annotations(anno_file)

    n_labels_written = 0
    n_background_imgs = 0
    n_bboxes_ok = 0
    n_bboxes_clamped = 0
    n_bboxes_dropped = 0
    report_rows = []

    for fn, boxes in tqdm(annotations.items(), desc="Convertendo"):
        if fn not in sizes:
            print(f"[SKIP] {fn} nao esta no inventario")
            continue
        W, H = sizes[fn]["width"], sizes[fn]["height"]
        label_path = out_dir / (Path(fn).stem + ".txt")

        lines = []
        for (x1, y1, x2, y2, c) in boxes:
            cx1 = max(0, min(x1, W))
            cy1 = max(0, min(y1, H))
            cx2 = max(0, min(x2, W))
            cy2 = max(0, min(y2, H))
            was_clamped = (cx1, cy1, cx2, cy2) != (x1, y1, x2, y2)

            bw = cx2 - cx1
            bh = cy2 - cy1
            if bw <= 0 or bh <= 0:
                n_bboxes_dropped += 1
                report_rows.append({"filename": fn, "action": "dropped_zero_area",
                                    "original": f"{x1},{y1},{x2},{y2},{c}"})
                continue

            cx = (cx1 + cx2) / 2.0 / W
            cy = (cy1 + cy2) / 2.0 / H
            nw = bw / W
            nh = bh / H
            lines.append(f"{c} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

            if was_clamped:
                n_bboxes_clamped += 1
            else:
                n_bboxes_ok += 1

        if lines:
            label_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            n_labels_written += 1
        else:
            n_background_imgs += 1

    # Salva relatorio
    if report_rows:
        pd.DataFrame(report_rows).to_csv(INTERIM_DIR / "04_conversion_report.csv", index=False)

    print("\n========== RESUMO DA CONVERSAO ==========")
    print(f"Arquivos de label (.txt) escritos : {n_labels_written}")
    print(f"Imagens sem bbox (background)     : {n_background_imgs}")
    print(f"Bboxes validas diretas            : {n_bboxes_ok}")
    print(f"Bboxes clampadas para borda       : {n_bboxes_clamped}")
    print(f"Bboxes descartadas (area<=0)      : {n_bboxes_dropped}")
    print(f"\nLabels em: {out_dir}")


if __name__ == "__main__":
    main()
