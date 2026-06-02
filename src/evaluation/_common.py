"""Utilidades compartilhadas entre os scripts de avaliacao."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = PROJECT_ROOT / "experiments"
CONFIGS = PROJECT_ROOT / "configs"
RESULTS = PROJECT_ROOT / "results"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"


import re

_TRAIN_RE = re.compile(r"^yolo11[nsm]_\d{8}_\d{6}$")


def find_runs() -> dict[str, Path]:
    """Encontra a run mais recente de cada variante (somente diretorios de
    treino com timestamp, ignora subpastas como _test_eval)."""
    runs: dict[str, Path] = {}
    for m in ("yolo11n", "yolo11s", "yolo11m"):
        candidates = [p for p in EXPERIMENTS.glob(f"{m}_*")
                      if p.is_dir() and _TRAIN_RE.match(p.name)
                      and (p / "weights" / "best.pt").exists()]
        candidates.sort(key=lambda p: p.name)
        if not candidates:
            raise FileNotFoundError(f"Nenhuma run de treino encontrada para {m} em {EXPERIMENTS}")
        runs[m] = candidates[-1]
    return runs


def best_pt(run_dir: Path) -> Path:
    p = run_dir / "weights" / "best.pt"
    if not p.exists():
        raise FileNotFoundError(f"best.pt nao existe em {p}")
    return p
