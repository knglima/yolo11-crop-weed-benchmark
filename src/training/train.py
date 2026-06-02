"""Treinamento de uma variante do YOLO11 para crop-weed binario.

Uso:
    python src/training/train.py --model yolo11n
    python src/training/train.py --model yolo11s
    python src/training/train.py --model yolo11m

Hiperparametros fixos (mesmos para as 3 variantes para comparacao justa):
  imgsz=640, epochs=150, patience=30, batch=auto, optimizer=SGD,
  lr0=0.01, cos_lr=True, seed=42
  augmentations = default do Ultralytics (mosaic, hsv, flip, etc.)

Resultados salvos em: experiments/{model}_{timestamp}/
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS = PROJECT_ROOT / "configs"
EXPERIMENTS = PROJECT_ROOT / "experiments"

VALID_MODELS = ("yolo11n", "yolo11s", "yolo11m")


def train(model_name: str, epochs: int = 150, imgsz: int = 640,
          patience: int = 30, seed: int = 42) -> None:
    if model_name not in VALID_MODELS:
        raise ValueError(f"Modelo invalido: {model_name}. Use um de {VALID_MODELS}")

    from ultralytics import YOLO
    import torch

    if not torch.cuda.is_available():
        print("[AVISO] CUDA nao detectado — treino na CPU sera muito lento")
    else:
        print(f"[OK] GPU: {torch.cuda.get_device_name(0)}, "
              f"{round(torch.cuda.get_device_properties(0).total_memory/1024**3,1)} GB")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{model_name}_{timestamp}"

    EXPERIMENTS.mkdir(parents=True, exist_ok=True)

    # "Trained from scratch" conforme o abstract do paper:
    # apenas arquitetura YOLO11 (do YAML), pesos randomizados.
    model = YOLO(f"{model_name}.yaml")

    print(f"\n{'='*60}")
    print(f"Iniciando treino: {run_name}")
    print(f"Data yaml   : {CONFIGS/'data.yaml'}")
    print(f"Output      : {EXPERIMENTS/run_name}")
    print(f"Hparams     : imgsz={imgsz} epochs={epochs} patience={patience} "
          f"seed={seed} optimizer=SGD lr0=0.01 cos_lr=True batch=auto")
    print(f"{'='*60}\n")

    start = time.time()
    model.train(
        data=str(CONFIGS / "data.yaml"),
        epochs=epochs,
        imgsz=imgsz,
        patience=patience,
        batch=-1,              # auto: maior batch que cabe na VRAM
        optimizer="SGD",
        lr0=0.01,
        cos_lr=True,
        seed=seed,
        project=str(EXPERIMENTS),
        name=run_name,
        exist_ok=False,
        verbose=True,
        plots=True,
    )
    elapsed = time.time() - start
    h, rem = divmod(int(elapsed), 3600)
    m, s = divmod(rem, 60)
    print(f"\n[OK] {model_name} treinado em {h}h{m:02d}m{s:02d}s")
    print(f"     Resultados: {EXPERIMENTS/run_name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=VALID_MODELS)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    train(args.model, epochs=args.epochs, imgsz=args.imgsz,
          patience=args.patience, seed=args.seed)


if __name__ == "__main__":
    main()
