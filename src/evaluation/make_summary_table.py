"""make_summary_table.py — gera tabela_resultados_print.png pro orientador.

Le results/tables/benchmark_final.csv e renderiza uma tabela bonita em PNG
para colar em apresentacao ou enviar pelo whatsapp.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import RESULTS

OUT = RESULTS / "orientador" / "tabela_resultados_print.png"
OUT.parent.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RESULTS / "tables" / "benchmark_final.csv")

# Selecionar e renomear colunas para a tabela apresentavel
cols = {
    "model": "Modelo",
    "params_M": "Params (M)",
    "gflops": "GFLOPs",
    "size_MB": "Tamanho (MB)",
    "mAP50": "mAP@50",
    "mAP50-95": "mAP@50-95",
    "fps_cuda": "FPS (GPU)",
    "fps_cpu": "FPS (CPU)",
    "peak_vram_MB_cuda": "VRAM (MB)",
}
table = df[list(cols.keys())].rename(columns=cols)

# Formatar numeros
table["Params (M)"] = table["Params (M)"].map(lambda x: f"{x:.2f}")
table["GFLOPs"] = table["GFLOPs"].map(lambda x: f"{x:.1f}")
table["Tamanho (MB)"] = table["Tamanho (MB)"].map(lambda x: f"{x:.1f}")
table["mAP@50"] = table["mAP@50"].map(lambda x: f"{x:.3f}")
table["mAP@50-95"] = table["mAP@50-95"].map(lambda x: f"{x:.3f}")
table["FPS (GPU)"] = table["FPS (GPU)"].map(lambda x: f"{x:.1f}")
table["FPS (CPU)"] = table["FPS (CPU)"].map(lambda x: f"{x:.1f}")
table["VRAM (MB)"] = table["VRAM (MB)"].map(lambda x: f"{x:.0f}")

# Plot
fig, ax = plt.subplots(figsize=(13, 3))
ax.axis("off")
ax.set_title(
    "YOLO11 Crop-Weed Detection — Resultados Finais (test set, 210 imagens)",
    fontsize=14, fontweight="bold", pad=18,
)

tbl = ax.table(
    cellText=table.values,
    colLabels=table.columns,
    cellLoc="center",
    loc="center",
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(11)
tbl.scale(1, 2.2)

# Estilo: cabecalho
for i, col in enumerate(table.columns):
    cell = tbl[(0, i)]
    cell.set_facecolor("#1f4e79")
    cell.set_text_props(color="white", fontweight="bold")

# Cores por modelo (1a coluna)
colors = {"yolo11n": "#1b9e77", "yolo11s": "#d95f02", "yolo11m": "#7570b3"}
for row_idx, model in enumerate(table["Modelo"], start=1):
    cell = tbl[(row_idx, 0)]
    cell.set_facecolor(colors.get(model, "#cccccc"))
    cell.set_text_props(color="white", fontweight="bold")

# Destacar mAP@50 vencedor (yolo11s)
best_row = table["mAP@50"].astype(float).idxmax() + 1
tbl[(best_row, 4)].set_facecolor("#fff3b0")
tbl[(best_row, 4)].set_text_props(fontweight="bold")

# Destacar FPS CPU vencedor (yolo11n)
best_fps = table["FPS (CPU)"].astype(float).idxmax() + 1
tbl[(best_fps, 7)].set_facecolor("#fff3b0")
tbl[(best_fps, 7)].set_text_props(fontweight="bold")

# Footer
fig.text(0.5, 0.02,
         "Hardware: NVIDIA RTX 3060 Ti 8GB | Treino do zero (sem pretreino) | "
         "150 epocas | seed=42",
         ha="center", fontsize=9, color="#555")

plt.savefig(OUT, dpi=300, bbox_inches="tight", facecolor="white")
print(f"Tabela salva em: {OUT}")
