"""03 — Normalizacao de classes (6 -> 2 + descartar Cocos_nucifera).

Aplica o CLASS_MAPPING:
  - Glycine_max (4)            -> crop (0)    # erro de rotulacao no dataset; e milho
  - Cardamine_bonariensis (0)  -> weed (1)
  - Digitaria_insularis  (1)   -> weed (1)
  - Dysphania_ambrosioides (3) -> weed (1)
  - Sorghum_halepense    (5)   -> weed (1)
  - Cocos_nucifera       (2)   -> DESCARTAR (erro grosseiro de rotulacao)

Imagens que ficarem sem nenhuma bbox apos o descarte sao MANTIDAS como
background images (sem arquivo de label correspondente), conforme decisao com
o usuario.

Saidas:
  data/interim/_annotations_binary.txt   (mesmo formato do Roboflow, mas com classes 0/1)
  data/interim/03_mapping_report.csv     (tabela antes/depois)
"""
from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (BINARY_CLASSES, CLASS_MAPPING, INTERIM_DIR,
                     ORIGINAL_CLASSES, RAW_DIR, parse_annotations)


def main() -> None:
    print("========== MAPEAMENTO QUE SERA APLICADO ==========")
    print(f"{'ID orig':<8} {'Nome original':<28} -> {'ID novo':<8} {'Classe binaria'}")
    for old_id, name in enumerate(ORIGINAL_CLASSES):
        new_id = CLASS_MAPPING[old_id]
        if new_id is None:
            print(f"{old_id:<8} {name:<28} -> DESCARTADO")
        else:
            print(f"{old_id:<8} {name:<28} -> {new_id:<8} {BINARY_CLASSES[new_id]}")
    print()

    annotations = parse_annotations(RAW_DIR / "_annotations.txt")

    new_annotations: dict[str, list[tuple[int, int, int, int, int]]] = {}
    original_counts = Counter()
    mapped_counts = Counter()
    discarded_bbox_count = 0
    imgs_that_become_empty = []

    for fn, boxes in annotations.items():
        new_boxes = []
        for (x1, y1, x2, y2, c) in boxes:
            original_counts[c] += 1
            new_c = CLASS_MAPPING.get(c)
            if new_c is None:
                discarded_bbox_count += 1
                continue
            new_boxes.append((x1, y1, x2, y2, new_c))
            mapped_counts[new_c] += 1
        new_annotations[fn] = new_boxes
        if boxes and not new_boxes:
            imgs_that_become_empty.append(fn)

    # Escreve arquivo novo
    out_anno = INTERIM_DIR / "_annotations_binary.txt"
    with open(out_anno, "w", encoding="utf-8") as f:
        for fn, boxes in new_annotations.items():
            parts = [fn]
            for (x1, y1, x2, y2, c) in boxes:
                parts.append(f"{x1},{y1},{x2},{y2},{c}")
            f.write(" ".join(parts) + "\n")

    # Relatorio
    report = INTERIM_DIR / "03_mapping_report.csv"
    with open(report, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["stage", "class_id", "class_name", "bbox_count"])
        for cid in sorted(original_counts):
            w.writerow(["original", cid, ORIGINAL_CLASSES[cid], original_counts[cid]])
        for cid in sorted(mapped_counts):
            w.writerow(["binary", cid, BINARY_CLASSES[cid], mapped_counts[cid]])

    print("========== RESUMO DO MAPEAMENTO ==========")
    print("Original:")
    for cid in sorted(original_counts):
        print(f"  [{cid}] {ORIGINAL_CLASSES[cid]:<28}: {original_counts[cid]:>6}")
    print(f"  TOTAL: {sum(original_counts.values())}")
    print(f"\nApos mapeamento binario (Cocos_nucifera descartado):")
    for cid in sorted(mapped_counts):
        print(f"  [{cid}] {BINARY_CLASSES[cid]:<28}: {mapped_counts[cid]:>6}")
    print(f"  TOTAL: {sum(mapped_counts.values())}")
    print(f"\nBboxes descartadas (Cocos_nucifera): {discarded_bbox_count}")
    print(f"Imagens que ficaram vazias (viram background): {len(imgs_that_become_empty)}")
    print(f"\nAnotacoes binarias salvas em : {out_anno}")
    print(f"Relatorio salvo em            : {report}")


if __name__ == "__main__":
    main()
