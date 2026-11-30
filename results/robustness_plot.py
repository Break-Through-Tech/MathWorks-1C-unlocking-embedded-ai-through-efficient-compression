"""
results/robustness_plot.py

Plots validation accuracy vs. Gaussian white noise SNR across all compression
methods using results/combined_robustness.csv and results/projection_robustness.csv.

Usage (from the repository root):
    python results/robustness_plot.py

Output:
    results/robustness_accuracy_vs_noise.png
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = Path(__file__).parent if "__file__" in globals() else Path("results")
COMB_ROB_CSV = RESULTS_DIR / "combined_robustness.csv"
PROJ_ROB_CSV = RESULTS_DIR / "projection_robustness.csv"
OUT_PATH = RESULTS_DIR / "robustness_accuracy_vs_noise.png"


def extract_noise_curve(sub_df):
    """Return mean validation accuracy (%) across Clean, 20, 15, 10, 5, and 0 dB SNR."""
    clean_acc = sub_df[sub_df["kind"] == "clean"]["accuracy"].mean() * 100
    noise_df = sub_df[sub_df["kind"] == "noise"].copy()
    noise_df["snr_db"] = noise_df["snr_db"].astype(int)
    noise_accs = [
        noise_df[noise_df["snr_db"] == snr]["accuracy"].mean() * 100
        for snr in (20, 15, 10, 5, 0)
    ]
    return [clean_acc] + noise_accs


def main():
    comb_rob = pd.read_csv(COMB_ROB_CSV, keep_default_na=False)
    proj_rob = pd.read_csv(PROJ_ROB_CSV, keep_default_na=False)

    snr_labels = ["Clean", "20 dB", "15 dB", "10 dB", "5 dB", "0 dB"]
    x_pos = np.arange(len(snr_labels))

    curves = [
        ("Dense 1D CNN (0.215 MB)", comb_rob[comb_rob["model"] == "Dense reference"], "#1f77b4", "-", "o", 2.4),
        ("Micro 1D CNN (0.014 MB)", comb_rob[comb_rob["model"] == "Micro"], "#17becf", "-", "P", 2.0),
        ("Micro + INT8 (0.008 MB)", comb_rob[comb_rob["model"] == "Micro + INT8"], "#bcbd22", "--", "*", 2.1),
        ("INT8 Quantized (0.059 MB)", comb_rob[comb_rob["model"].str.startswith("INT8")], "#2ca02c", ":", "v", 2.3),
        ("Projected 10% Aug (0.058 MB)", proj_rob[(proj_rob["model"] == "augmented") & (proj_rob["keep"] == 0.1)], "#d62728", "-", "X", 2.0),
        ("Projected 10% Clean (0.058 MB)", proj_rob[(proj_rob["model"] == "clean") & (proj_rob["keep"] == 0.1)], "#d62728", "--", "X", 1.8),
        ("Projected 10% Aug + INT8 (0.021 MB)", comb_rob[comb_rob["model"] == "Projected 10% + INT8"], "#8c564b", "-.", "h", 2.0),
        ("Pruned 90% (0.026 MB)", comb_rob[comb_rob["model"] == "Pruned 90%"], "#e67e22", "-", "^", 1.9),
        ("Pruned 97% (0.012 MB)", comb_rob[comb_rob["model"] == "Pruned 97%"], "#e67e22", "--", "^", 1.8),
        ("Pruned 97% + INT8 (0.005 MB)", comb_rob[comb_rob["model"] == "Pruned 97% + INT8"], "#e377c2", "-", "*", 2.4),
    ]

    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    for label, sub_df, color, ls, marker, lw in curves:
        ax.plot(x_pos, extract_noise_curve(sub_df), linestyle=ls, color=color,
                marker=marker, linewidth=lw, markersize=7, label=label, alpha=0.92)

    ax.axhline(100 / 3, linestyle=":", color="#888888", linewidth=1.2)
    ax.text(4.95, 35.0, "Random chance (33.3%)", ha="right", fontsize=8.5, color="#666666")
    ax.axvspan(3.78, 4.22, color="#f2f2f2", alpha=0.8, zorder=0)
    ax.text(4.0, 46, "5 dB SNR:\nkey separation\nbetween methods", ha="center", fontsize=8.5,
            color="#444444", bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc"))

    ax.set_xticks(x_pos)
    ax.set_xticklabels(snr_labels, fontsize=10)
    ax.set_xlabel("Noise Condition (Gaussian White Noise SNR — Lower dB = Harsher Noise)", fontsize=10.5)
    ax.set_ylabel("Validation Accuracy (%, Mean of 3 Noise Draws)", fontsize=10.5)
    ax.set_title("Noise Robustness Across Compression Methods (27 Validation Windows)",
                 fontsize=12, fontweight="bold")
    ax.set_ylim(30, 104)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=8.5, ncol=2, frameon=True)
    fig.tight_layout()
    fig.savefig(OUT_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
