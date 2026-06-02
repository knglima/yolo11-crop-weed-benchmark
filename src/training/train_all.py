"""Treina as 3 variantes do YOLO11 (n, s, m) sequencialmente.

Uso:
    python src/training/train_all.py

Cada modelo eh treinado sob os mesmos hiperparametros (seed=42, imgsz=640,
150 epocas com patience=30). Se algum modelo falhar, o script continua com o
proximo e registra o erro.

Log consolidado em: experiments/train_all.log
"""
from __future__ import annotations

import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import train, VALID_MODELS  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOG_FILE = PROJECT_ROOT / "experiments" / "train_all.log"


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main() -> None:
    log(f"===== Iniciando treino sequencial das variantes {VALID_MODELS} =====")
    total_start = time.time()
    results: dict[str, str] = {}

    for m in VALID_MODELS:
        log(f"--- {m}: INICIANDO ---")
        t0 = time.time()
        try:
            train(m)
            dt = time.time() - t0
            h, rem = divmod(int(dt), 3600)
            mn, s = divmod(rem, 60)
            results[m] = f"OK ({h}h{mn:02d}m{s:02d}s)"
            log(f"--- {m}: CONCLUIDO em {h}h{mn:02d}m{s:02d}s ---")
        except Exception as e:
            results[m] = f"FALHOU: {e}"
            log(f"--- {m}: FALHOU ---")
            log(traceback.format_exc())

    total_dt = time.time() - total_start
    h, rem = divmod(int(total_dt), 3600)
    mn, _ = divmod(rem, 60)
    log(f"===== Treino sequencial encerrado em {h}h{mn:02d}m =====")
    for m, r in results.items():
        log(f"  {m}: {r}")


if __name__ == "__main__":
    main()
