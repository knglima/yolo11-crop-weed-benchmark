"""benchmark_speed.py — medidas de custo computacional.

Para cada modelo mede:
  - N de parametros (do summary fused)
  - GFLOPs (fused)
  - Tamanho do .pt em MB
  - Inference time @ batch=1:
      * inference_ms     : custo do forward pass (reportado pelo Ultralytics)
      * preprocess_ms    : resize/normalize
      * postprocess_ms   : NMS, draw
      * total_ms         : inference + pre + post (o que o usuario "sente")
      Metodo: warm-up de 20 imagens, medicao em 200 imagens com imagens ja
      decodificadas em memoria (cv2.imread pre-executado), para evitar que o
      custo de IO de JPEGs grandes (5472x3648, ~5 MB cada) contamine o sinal.
  - FPS = 1000 / total_ms
  - Pico de VRAM usado durante inferencia (so em GPU)
  Em CPU E em GPU separadamente, simulando edge deployment.

Saida: results/tables/benchmark_speed.csv
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import DATA_PROCESSED, RESULTS, best_pt, find_runs


WARMUP = 20
MEASURE = 200
SEED = 42


def select_test_images(n: int) -> list[Path]:
    random.seed(SEED)
    test_dir = DATA_PROCESSED / "images" / "test"
    imgs = sorted(test_dir.glob("*.jpg"))
    if len(imgs) < n + WARMUP:
        out: list[Path] = []
        while len(out) < n + WARMUP:
            out += imgs
        return out[: n + WARMUP]
    return random.sample(imgs, n + WARMUP)


def preload_images(paths: list[Path]) -> list[np.ndarray]:
    """Decodifica todos os JPEGs uma unica vez e mantem em RAM (BGR numpy)."""
    arrs = []
    for p in paths:
        # cv2.imread falha com caracteres unicode no path (Windows). Workaround:
        data = np.fromfile(str(p), dtype=np.uint8)
        arrs.append(cv2.imdecode(data, cv2.IMREAD_COLOR))
    return arrs


def benchmark_one(model_name: str, weights: Path, device: str,
                  imgs: list[np.ndarray]) -> dict:
    from ultralytics import YOLO

    print(f"\n  Benchmark {model_name} @ {device} ...")
    model = YOLO(str(weights))
    model.to(device)
    if hasattr(model, "fuse"):
        model.fuse()

    size_mb = weights.stat().st_size / (1024 ** 2)
    n_params = sum(p.numel() for p in model.model.parameters())
    try:
        from ultralytics.utils.torch_utils import get_flops
        gflops = float(get_flops(model.model, imgsz=640))
    except Exception as e:
        print(f"    [aviso] GFLOPs n/d: {e}")
        gflops = None

    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    # Warm-up
    for i in range(WARMUP):
        _ = model.predict(imgs[i], imgsz=640, device=device, verbose=False,
                          save=False, conf=0.25)
    if device == "cuda":
        torch.cuda.synchronize()

    # Medicao
    pre_ms = np.zeros(MEASURE)
    inf_ms = np.zeros(MEASURE)
    post_ms = np.zeros(MEASURE)
    for i in range(MEASURE):
        img = imgs[WARMUP + i]
        results = model.predict(img, imgsz=640, device=device, verbose=False,
                                save=False, conf=0.25)
        speed = results[0].speed  # dict com chaves preprocess/inference/postprocess (ms)
        pre_ms[i] = speed["preprocess"]
        inf_ms[i] = speed["inference"]
        post_ms[i] = speed["postprocess"]

    total_ms = pre_ms + inf_ms + post_ms
    fps = 1000.0 / total_ms.mean() if total_ms.mean() > 0 else 0.0

    peak_vram_mb = None
    if device == "cuda" and torch.cuda.is_available():
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    return {
        "model": model_name,
        "device": device,
        "params_M": n_params / 1e6,
        "gflops": gflops,
        "size_MB": size_mb,
        "preprocess_ms": float(pre_ms.mean()),
        "inference_ms": float(inf_ms.mean()),
        "postprocess_ms": float(post_ms.mean()),
        "total_ms": float(total_ms.mean()),
        "total_ms_std": float(total_ms.std()),
        "fps": fps,
        "peak_vram_MB": peak_vram_mb,
        "n_warmup": WARMUP,
        "n_measure": MEASURE,
    }


def main() -> None:
    tables_dir = RESULTS / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    runs = find_runs()
    img_paths = select_test_images(MEASURE)
    print(f"Selecionadas {len(img_paths)} imagens ({WARMUP} warm-up + {MEASURE} medicao)")
    print("Pre-carregando imagens em memoria (evita custo de I/O no loop)...")
    imgs = preload_images(img_paths)

    rows: list[dict] = []
    devices = ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]
    for device in devices:
        if device == "cuda":
            print(f"\n=== GPU: {torch.cuda.get_device_name(0)} ===")
        else:
            print("\n=== CPU ===")
        for m, run in runs.items():
            rows.append(benchmark_one(m, best_pt(run), device, imgs))

    df = pd.DataFrame(rows)
    out = tables_dir / "benchmark_speed.csv"
    df.to_csv(out, index=False)
    print(f"\nBenchmark salvo em: {out}")
    print("\n========== RESUMO ==========")
    cols = ["model", "device", "params_M", "gflops", "size_MB",
            "preprocess_ms", "inference_ms", "postprocess_ms",
            "total_ms", "fps", "peak_vram_MB"]
    with pd.option_context("display.float_format", "{:.3f}".format):
        print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
