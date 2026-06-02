"""generate_report.py — consolidacao final para o paper.

Junta evaluation_test.csv + benchmark_speed.csv em uma tabela unica e gera
os graficos em 300 DPI prontos para colar no poster/artigo.

Saidas em results/:
  tables/benchmark_final.csv          tabela unificada
  tables/benchmark_final.xlsx         mesma tabela em Excel
  figures/map_comparison.png          mAP@50 e mAP@50-95 por modelo
  figures/tradeoff_map_vs_fps.png     mAP vs FPS (CPU e GPU)
  figures/tradeoff_map_vs_params.png  mAP vs numero de parametros
  figures/pr_curves_val.png           curvas P-R (do training, val set)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import RESULTS, find_runs

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.size": 11,
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLORS = {"yolo11n": "#1b9e77", "yolo11s": "#d95f02", "yolo11m": "#7570b3"}


def consolidate_tables(tables_dir: Path) -> pd.DataFrame:
    eval_df = pd.read_csv(tables_dir / "evaluation_test.csv")
    speed_df = pd.read_csv(tables_dir / "benchmark_speed.csv")

    # Pega so as linhas globais (class == 'all') do eval
    eval_all = eval_df[eval_df["class"] == "all"].drop(columns=["class", "split"])

    # Pivot do speed para ter colunas _gpu e _cpu
    pivot = speed_df.pivot(index="model",
                           columns="device",
                           values=["inference_ms", "total_ms", "fps", "peak_vram_MB"])
    pivot.columns = [f"{c[0]}_{c[1]}" for c in pivot.columns]
    pivot = pivot.reset_index()

    statics = speed_df[speed_df["device"] == speed_df["device"].iloc[0]][
        ["model", "params_M", "gflops", "size_MB"]]

    final = eval_all.merge(statics, on="model").merge(pivot, on="model")
    return final


def plot_map_comparison(df: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(df))
    width = 0.35
    ax.bar(x - width/2, df["mAP50"], width, label="mAP@0.5",
           color=[COLORS[m] for m in df["model"]], edgecolor="black", linewidth=0.6)
    ax.bar(x + width/2, df["mAP50-95"], width, label="mAP@0.5:0.95",
           color=[COLORS[m] for m in df["model"]], alpha=0.55,
           edgecolor="black", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(df["model"])
    ax.set_ylabel("mAP")
    ax.set_title("Detection accuracy on test set — YOLO11 variants")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", frameon=False)
    for i, (m, a, b) in enumerate(zip(df["model"], df["mAP50"], df["mAP50-95"])):
        ax.text(i - width/2, a + 0.01, f"{a:.3f}", ha="center", fontsize=9)
        ax.text(i + width/2, b + 0.01, f"{b:.3f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_tradeoff_fps(df: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    for _, row in df.iterrows():
        m = row["model"]
        ax.scatter(row["fps_cuda"], row["mAP50"], s=220, color=COLORS[m],
                   edgecolor="black", linewidth=0.8, zorder=3, label=f"{m} (GPU)")
        ax.scatter(row["fps_cpu"], row["mAP50"], s=220, color=COLORS[m],
                   edgecolor="black", linewidth=0.8, zorder=3, marker="s",
                   alpha=0.6, label=f"{m} (CPU)")
        ax.annotate(m, (row["fps_cuda"], row["mAP50"]),
                    xytext=(8, 4), textcoords="offset points", fontsize=9)
        ax.annotate(m, (row["fps_cpu"], row["mAP50"]),
                    xytext=(8, -12), textcoords="offset points",
                    fontsize=9, alpha=0.6)
    ax.set_xlabel("Inference FPS (single image, batch=1)")
    ax.set_ylabel("mAP@0.5 (test set)")
    ax.set_title("Accuracy vs. Speed trade-off — YOLO11 variants")
    ax.set_xscale("log")
    ax.grid(linestyle="--", alpha=0.4)
    handles, labels = ax.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax.legend(uniq.values(), uniq.keys(), loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_tradeoff_params(df: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for _, row in df.iterrows():
        m = row["model"]
        ax.scatter(row["params_M"], row["mAP50"], s=260, color=COLORS[m],
                   edgecolor="black", linewidth=0.8, zorder=3)
        ax.annotate(m, (row["params_M"], row["mAP50"]),
                    xytext=(8, 4), textcoords="offset points", fontsize=10)
    ax.set_xlabel("Parameters (millions)")
    ax.set_ylabel("mAP@0.5 (test set)")
    ax.set_title("Detection accuracy vs. model size")
    ax.grid(linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def copy_pr_curves(figures_dir: Path) -> None:
    """Copia as curvas P-R geradas pelo Ultralytics durante o training."""
    runs = find_runs()
    for m, run in runs.items():
        for fn in ("PR_curve.png", "P_curve.png", "R_curve.png", "F1_curve.png"):
            src = run / fn
            if src.exists():
                dst = figures_dir / f"{fn.replace('.png','')}_{m}.png"
                shutil.copy2(src, dst)


def main() -> None:
    tables_dir = RESULTS / "tables"
    figures_dir = RESULTS / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    df = consolidate_tables(tables_dir)
    df = df.sort_values("params_M").reset_index(drop=True)

    df.to_csv(tables_dir / "benchmark_final.csv", index=False)
    try:
        df.to_excel(tables_dir / "benchmark_final.xlsx", index=False)
    except Exception as e:
        print(f"[aviso] nao consegui salvar xlsx (openpyxl?): {e}")

    plot_map_comparison(df, figures_dir / "map_comparison.png")
    plot_tradeoff_fps(df, figures_dir / "tradeoff_map_vs_fps.png")
    plot_tradeoff_params(df, figures_dir / "tradeoff_map_vs_params.png")
    copy_pr_curves(figures_dir)

    print("\n========== TABELA FINAL ==========")
    print(df.to_string(index=False))
    print(f"\nTabela CSV : {tables_dir / 'benchmark_final.csv'}")
    print(f"Figuras em : {figures_dir}")
    for p in sorted(figures_dir.glob("*.png")):
        print(f"  - {p.name}")


if __name__ == "__main__":
    main()
