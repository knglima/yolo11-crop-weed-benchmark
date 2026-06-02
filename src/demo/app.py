"""app.py — demo Gradio com as 3 variantes YOLO11 lado-a-lado.

Carrega yolo11n/s/m, recebe uma imagem do usuario, roda inferencia nas 3
e retorna as imagens anotadas + tabela comparativa (latencia, # deteccoes).

Como usar:
  .venv/Scripts/python.exe src/demo/app.py
  -> abre http://127.0.0.1:7860
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import pandas as pd
import torch
from PIL import Image

# Workaround para bug em gradio_client.utils: schemas booleanos (True/False JSON
# Schema valido) crasham com "argument of type 'bool' is not iterable".
import gradio_client.utils as _gcu  # noqa: E402
_orig_get_type = _gcu.get_type
def _safe_get_type(schema):
    if isinstance(schema, bool):
        return "Any"
    return _orig_get_type(schema)
_gcu.get_type = _safe_get_type
_orig_j2p = _gcu._json_schema_to_python_type
def _safe_j2p(schema, defs=None):
    if isinstance(schema, bool):
        return "Any"
    return _orig_j2p(schema, defs)
_gcu._json_schema_to_python_type = _safe_j2p

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from _common import DATA_PROCESSED, best_pt, find_runs

from ultralytics import YOLO


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[demo] device = {DEVICE}")

print("[demo] carregando modelos...")
RUNS = find_runs()
MODELS: dict[str, YOLO] = {}
for name, run in RUNS.items():
    m = YOLO(str(best_pt(run)))
    m.to(DEVICE)
    if hasattr(m, "fuse"):
        m.fuse()
    MODELS[name] = m
    print(f"  {name}: {best_pt(run).name}")
print("[demo] modelos prontos.")

# Exemplos do test set (paths como string, Gradio lida com unicode)
TEST_DIR = DATA_PROCESSED / "images" / "test"
EXAMPLES = [[str(p)] for p in sorted(TEST_DIR.glob("*.jpg"))[:6]]


def _to_bgr(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def _to_rgb(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))


TABLE_CSS = """
<style>
.cmp{border-collapse:collapse;font-family:DejaVu Sans,Arial;font-size:14px;width:100%}
.cmp th,.cmp td{border:1px solid #888;padding:6px 10px;text-align:right}
.cmp th{background:#222;color:#fff}
.cmp td:first-child,.cmp th:first-child{text-align:left}
</style>
"""


def _render_table(rows: list[dict]) -> str:
    head = "<tr>" + "".join(f"<th>{k}</th>" for k in rows[0].keys()) + "</tr>"
    body = "".join(
        "<tr>" + "".join(f"<td>{v}</td>" for v in r.values()) + "</tr>" for r in rows
    )
    return TABLE_CSS + f"<table class='cmp'>{head}{body}</table>"


def predict(image: Image.Image, conf: float, iou: float):
    if image is None:
        return None, None, None, ""

    img_bgr = _to_bgr(image)

    out_imgs: dict[str, Image.Image] = {}
    rows: list[dict] = []
    for name, model in MODELS.items():
        t0 = time.perf_counter()
        results = model.predict(img_bgr, imgsz=640, device=DEVICE,
                                conf=conf, iou=iou, verbose=False, save=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        r = results[0]
        annotated = r.plot()  # BGR numpy com bboxes
        out_imgs[name] = _to_rgb(annotated)

        boxes = r.boxes
        n_total = int(len(boxes)) if boxes is not None else 0
        cls = boxes.cls.cpu().numpy().astype(int) if (boxes is not None and len(boxes) > 0) else np.array([])
        n_crop = int((cls == 0).sum())
        n_weed = int((cls == 1).sum())
        rows.append({
            "model": name,
            "latency_ms": round(elapsed_ms, 1),
            "fps": round(1000.0 / elapsed_ms, 1) if elapsed_ms > 0 else 0,
            "n_detections": n_total,
            "n_crop": n_crop,
            "n_weed": n_weed,
        })

    return out_imgs["yolo11n"], out_imgs["yolo11s"], out_imgs["yolo11m"], _render_table(rows)


DESCRIPTION = f"""
# YOLO11 Crop-Weed Detection — Variant Comparison

Compara as 3 variantes (**nano / small / medium**) treinadas do zero no
dataset binario crop (milho) vs weed (4 ervas daninhas).

- **Device:** `{DEVICE}`
- **Treino:** 150 epochs (early stop, patience=30), SGD lr=0.01, imgsz=640, seed=42
- **Test set mAP@50:** n=0.788 / s=0.805 / m=0.804

Faca upload de uma imagem ou clique em um exemplo abaixo.
"""

with gr.Blocks(title="YOLO11 Crop-Weed Demo") as demo:
    gr.Markdown(DESCRIPTION)
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(type="pil", label="Imagem de entrada")
            conf = gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="Confidence threshold")
            iou = gr.Slider(0.1, 0.9, value=0.45, step=0.05, label="IoU threshold (NMS)")
            btn = gr.Button("Run inference", variant="primary")
            gr.Examples(examples=EXAMPLES, inputs=inp, label="Exemplos do test set")
        with gr.Column(scale=2):
            with gr.Row():
                out_n = gr.Image(type="pil", label="yolo11n (2.6M params)")
                out_s = gr.Image(type="pil", label="yolo11s (9.4M params)")
                out_m = gr.Image(type="pil", label="yolo11m (20M params)")
            table = gr.HTML(label="Comparativo")

    btn.click(predict, inputs=[inp, conf, iou], outputs=[out_n, out_s, out_m, table])


if __name__ == "__main__":
    # bind 0.0.0.0 → acessivel via 127.0.0.1, localhost E pelo IP da LAN
    # share=True → tambem cria link publico gradio.live como backup
    import os
    os.environ["PYTHONUNBUFFERED"] = "1"
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,
        show_error=True,
        inbrowser=True,
        show_api=False,
        prevent_thread_lock=False,
    )
