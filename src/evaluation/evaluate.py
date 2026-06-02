"""evaluate.py — avaliacao dos 3 modelos YOLO11 no split de TESTE.

Para cada variante (yolo11n/s/m) usa o best.pt da run mais recente e roda
`model.val(split='test')` em configs/data.yaml, coletando:
  - mAP@0.5, mAP@0.5:0.95, precision, recall, F1 (global e por classe)
  - matriz de confusao (normalizada e absoluta)

Saidas:
  results/tables/evaluation_test.csv
  results/figures/confusion_matrix_<modelo>.png (copiado do run de val)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import CONFIGS, RESULTS, best_pt, find_runs


def main() -> None:
    from ultralytics import YOLO

    runs = find_runs()
    print("Runs encontradas:")
    for m, p in runs.items():
        print(f"  {m}: {p.name}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    tables_dir = RESULTS / "tables"
    figures_dir = RESULTS / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []

    for model_name, run_dir in runs.items():
        print(f"\n{'='*60}")
        print(f"Avaliando {model_name} no TEST set")
        print(f"{'='*60}")

        weights = best_pt(run_dir)
        model = YOLO(str(weights))

        val_dir_name = f"{model_name}_test_eval"
        results = model.val(
            data=str(CONFIGS / "data.yaml"),
            split="test",
            imgsz=640,
            batch=16,
            device=0,
            plots=True,
            save_json=False,
            project=str(run_dir.parent),
            name=val_dir_name,
            exist_ok=True,
            verbose=True,
        )

        # Metricas globais
        metrics_global = {
            "model": model_name,
            "split": "test",
            "class": "all",
            "mAP50": float(results.box.map50),
            "mAP50-95": float(results.box.map),
            "precision": float(results.box.mp),
            "recall": float(results.box.mr),
            "f1": float(2 * results.box.mp * results.box.mr /
                       (results.box.mp + results.box.mr + 1e-9)),
        }
        rows.append(metrics_global)

        # Metricas por classe
        names = results.names  # {0: 'crop', 1: 'weed'}
        for i, class_name in names.items():
            p = float(results.box.p[i]) if i < len(results.box.p) else None
            r = float(results.box.r[i]) if i < len(results.box.r) else None
            ap50 = float(results.box.ap50[i]) if i < len(results.box.ap50) else None
            ap = float(results.box.ap[i]) if i < len(results.box.ap) else None
            f1 = (2 * p * r / (p + r + 1e-9)) if (p is not None and r is not None) else None
            rows.append({
                "model": model_name, "split": "test", "class": class_name,
                "mAP50": ap50, "mAP50-95": ap,
                "precision": p, "recall": r, "f1": f1,
            })

        # Copia a matriz de confusao para results/figures
        val_path = run_dir.parent / val_dir_name
        cm_src = val_path / "confusion_matrix_normalized.png"
        cm_dst = figures_dir / f"confusion_matrix_{model_name}.png"
        if cm_src.exists():
            shutil.copy2(cm_src, cm_dst)
            print(f"  Matriz de confusao copiada: {cm_dst.name}")

    df = pd.DataFrame(rows)
    out_csv = tables_dir / "evaluation_test.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nResultados salvos em: {out_csv}")
    print("\n========== TABELA FINAL (test) ==========")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
