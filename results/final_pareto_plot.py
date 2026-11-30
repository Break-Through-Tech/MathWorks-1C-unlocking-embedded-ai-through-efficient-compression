"""
results/final_pareto_plot.py

Generates the final Pareto frontier charts from results/experiments.csv:
    - results/pareto_accuracy_vs_size.png
    - results/pareto_accuracy_vs_latency.png

Usage (from the repository root):
    python results/final_pareto_plot.py
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = Path(__file__).parent if "__file__" in globals() else Path("results")
EXP_CSV = RESULTS_DIR / "experiments.csv"

# Shipped file size (MB) of the dense 1D CNN reference model (experiment_id = 1)
REF_SIZE_MB = 0.214793

# Duplicate dense reference rows re-timed in separate sessions
DUPLICATE_DENSE_IDS = {6, 23, 25, 31}

# Single-machine EC2 (t3.micro) mean latencies (ms/sample, batch=1, n=100).
# Models missing or invalid in the EC2 run (the 10 final Projection models)
# are omitted so different hardware is never mixed.
EC2_LATENCY_MS = {
    0:  0.823998,
    1:  0.945488,
    2:  0.422200,
    3:  1.129791,
    4:  1.075113,
    5:  1.533345,
    7:  1.036316,
    8:  1.021261,
    9:  1.019027,
    10: 1.019921,
    11: 1.009481,
    12: 1.069317,
    13: 1.597635,
    14: 1.030654,
    15: 1.018582,
    16: 1.020964,
    17: 1.024934,
    18: 1.028531,
    19: 1.025970,
    20: 1.016727,
    21: 0.998266,
    22: 1.006377,
    24: 1.187100,
    37: 1.031728,
    38: 2.240653,
    39: 1.881155,
    40: 0.616860,
}

PALETTE = {
    "Baseline: SVM": "#4d4d4d",
    "Baseline: 2D CNN": "#9467bd",
    "Baseline: Dense 1D CNN": "#1f77b4",
    "Baseline: Micro 1D CNN": "#17becf",
    "Pruning": "#e67e22",
    "Quantization": "#2ca02c",
    "Projection": "#d62728",
    "Pruning + Quantization": "#e377c2",
    "Projection + Quantization": "#8c564b",
    "Micro + Quantization": "#bcbd22",
}

MARKERS = {
    "Baseline: SVM": "D",
    "Baseline: 2D CNN": "s",
    "Baseline: Dense 1D CNN": "o",
    "Baseline: Micro 1D CNN": "P",
    "Pruning": "^",
    "Quantization": "v",
    "Projection": "X",
    "Pruning + Quantization": "*",
    "Projection + Quantization": "h",
    "Micro + Quantization": "*",
}


def categorize_method(row):
    """Map each experiment row to a clear display group for plotting."""
    comp = str(row["compression"]).strip()
    model = str(row["model"]).strip().lower()
    notes = str(row["notes"]).lower()
    is_micro = ("micro_selected" in notes) or notes.startswith("micro optimized")

    if comp in ("", "None"):
        if "svm" in model:
            return "Baseline: SVM"
        if "2d cnn" in model:
            return "Baseline: 2D CNN"
        if is_micro:
            return "Baseline: Micro 1D CNN"
        return "Baseline: Dense 1D CNN"
    if comp == "Quantization" and is_micro:
        return "Micro + Quantization"
    return comp


def load_clean_experiments(csv_path):
    """Load experiments.csv with keep_default_na=False and remove duplicate dense rows."""
    df_raw = pd.read_csv(csv_path, keep_default_na=False)
    for col in ("experiment_id", "accuracy_test", "model_size_mb", "latency_ms_per_sample"):
        df_raw[col] = pd.to_numeric(df_raw[col], errors="coerce")

    df = df_raw[~df_raw["experiment_id"].isin(DUPLICATE_DENSE_IDS)].copy()

    if "compression_ratio" not in df.columns:
        df["compression_ratio"] = df.apply(
            lambda r: np.nan
            if r["model"] in ("SVM", "2D CNN (Spectrogram)")
            else REF_SIZE_MB / r["model_size_mb"],
            axis=1,
        )
    else:
        df["compression_ratio"] = pd.to_numeric(df["compression_ratio"], errors="coerce")

    df["method_group"] = df.apply(categorize_method, axis=1)

    csv_has_unified_ec2 = df["notes"].str.contains("one session", case=False).sum() > 20
    if csv_has_unified_ec2:
        df["plot_latency_ms"] = df["latency_ms_per_sample"]
        latency_subtitle = "Single-Session EC2 CPU Benchmark (Batch Size = 1, 1 Thread)"
    else:
        df["plot_latency_ms"] = df["experiment_id"].map(EC2_LATENCY_MS)
        latency_subtitle = "Single-Machine EC2 t3.micro CPU Benchmark (27 Matched Models, Batch Size = 1)"

    return df, latency_subtitle


def compute_pareto_frontier(data, cost_col):
    """Return non-dominated rows sorted ascending by cost."""
    valid = data.dropna(subset=[cost_col, "accuracy_test"]).copy()
    ordered = valid.sort_values([cost_col, "accuracy_test"], ascending=[True, False])

    frontier = []
    best_acc = -float("inf")
    for _, row in ordered.iterrows():
        if row["accuracy_test"] > best_acc:
            frontier.append(row)
            best_acc = row["accuracy_test"]
    return pd.DataFrame(frontier)


def plot_pareto_size(df, out_path):
    fig, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(16, 6.2))
    pf_size = compute_pareto_frontier(df, "model_size_mb")

    for ax, use_log, subtitle in [
        (ax_lin, False, "Full Range (Linear Size Scale)"),
        (ax_log, True, "High-Accuracy Zoom (Log Size Scale)"),
    ]:
        for group, sub in df.groupby("method_group"):
            ms = 170 if MARKERS[group] == "*" else 80
            ax.scatter(
                sub["model_size_mb"], sub["accuracy_test"] * 100,
                label=group, color=PALETTE[group], marker=MARKERS[group],
                s=ms, alpha=0.9, edgecolors="white", linewidths=0.6, zorder=4,
            )

        fx = list(pf_size["model_size_mb"]) + [df["model_size_mb"].max() * 1.08]
        fy = list(pf_size["accuracy_test"] * 100) + [pf_size["accuracy_test"].iloc[-1] * 100]
        ax.plot(fx, fy, linestyle="--", color="#333333", linewidth=1.6,
                drawstyle="steps-post", label="Pareto frontier", zorder=3)

        if use_log:
            ax.set_xscale("log")
            ax.set_ylim(95.5, 102.2)
            ax.set_xlim(0.004, 0.34)
            log_labels = {
                0:  ("SVM\n98.0% (5.0 KB)", (8, -10)),
                38: ("Pruned 97% + INT8\n41.3x (5.2 KB)", (-4, 24)),
                40: ("Micro + INT8\n27.2x (7.9 KB)", (6, -34)),
                15: ("Pruned 97%\n17.9x (12.0 KB)", (-28, 36)),
                2:  ("Micro 1D CNN\n15.7x (13.6 KB)", (8, -56)),
                39: ("Proj 10% + INT8\n10.1x (21.2 KB)", (2, 18)),
                37: ("2D CNN (Spec)\n(38.5 KB)", (-18, -36)),
                34: ("Proj 10% (Aug)\n3.7x (57.7 KB)", (-26, 26)),
                24: ("INT8\n3.6x (59.3 KB)", (10, -34)),
                1:  ("Dense 1D CNN\n1.0x (214.8 KB)", (-72, -32)),
            }
            for exp_id, (txt, offset) in log_labels.items():
                match = df[df["experiment_id"] == exp_id]
                if not match.empty:
                    r = match.iloc[0]
                    ax.annotate(txt, (r["model_size_mb"], r["accuracy_test"] * 100),
                                textcoords="offset points", xytext=offset, fontsize=8,
                                arrowprops=dict(arrowstyle="-", color="#777777", lw=0.8))
        else:
            ax.set_ylim(28, 107)
            ax.axhline(100 / 3, linestyle=":", color="#888888", linewidth=1.1)
            ax.text(0.155, 35.5, "Chance (33.3%)", fontsize=8.5, color="#666666")
            for exp_id, txt, offset in [
                (1,  "Dense 1D CNN (0.215 MB)", (-115, -20)),
                (38, "Pruned 97% + INT8 (0.005 MB)", (10, -18)),
                (21, "Structured 75% (81.4%)", (8, 0)),
                (22, "Structured 90% (47.1%)", (8, 0)),
                (17, "Unstructured 99% (37.3%)", (8, 4)),
            ]:
                match = df[df["experiment_id"] == exp_id]
                if not match.empty:
                    r = match.iloc[0]
                    ax.annotate(txt, (r["model_size_mb"], r["accuracy_test"] * 100),
                                textcoords="offset points", xytext=offset, fontsize=8)

        ax.set_xlabel("Shipped Model Size (MB)", fontsize=10)
        ax.set_ylabel("Test Accuracy (%)", fontsize=10)
        ax.set_title(subtitle, fontsize=11, fontweight="bold")
        ax.grid(True, alpha=0.3)

    handles, labels = ax_lin.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.5,
               frameon=True, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle("Pareto Analysis: Test Accuracy vs. Shipped Model Size", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0.08, 1, 0.95])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_pareto_latency(df, latency_subtitle, out_path):
    valid_lat = df.dropna(subset=["plot_latency_ms"]).copy()
    pf_lat = compute_pareto_frontier(valid_lat, "plot_latency_ms")

    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    for group, sub in valid_lat.groupby("method_group"):
        ms = 170 if MARKERS[group] == "*" else 80
        ax.scatter(
            sub["plot_latency_ms"], sub["accuracy_test"] * 100,
            label=group, color=PALETTE[group], marker=MARKERS[group],
            s=ms, alpha=0.9, edgecolors="white", linewidths=0.6, zorder=4,
        )

    fx = list(pf_lat["plot_latency_ms"]) + [valid_lat["plot_latency_ms"].max() * 1.05]
    fy = list(pf_lat["accuracy_test"] * 100) + [pf_lat["accuracy_test"].iloc[-1] * 100]
    ax.plot(fx, fy, linestyle="--", color="#333333", linewidth=1.6,
            drawstyle="steps-post", label="Pareto frontier", zorder=3)

    for exp_id, txt, offset in [
        (2,  "Micro 1D CNN\n(0.42 ms)", (-12, 22)),
        (40, "Micro + INT8\n(0.62 ms)", (-18, -36)),
        (0,  "SVM (predict only)\n(0.82 ms)", (-25, -42)),
        (1,  "Dense 1D CNN Ref\n(0.95 ms)", (-58, 26)),
        (15, "Pruned 97%\n(1.02 ms)", (2, 26)),
        (37, "2D CNN (+STFT)\n(1.03 ms)", (-6, -38)),
        (24, "INT8\n(1.19 ms)", (10, 22)),
        (39, "Proj 10% + INT8\n(1.88 ms)", (-20, -34)),
        (38, "Pruned 97% + INT8\n(2.24 ms)", (-55, -34)),
    ]:
        match = valid_lat[valid_lat["experiment_id"] == exp_id]
        if not match.empty:
            r = match.iloc[0]
            ax.annotate(txt, (r["plot_latency_ms"], r["accuracy_test"] * 100),
                        textcoords="offset points", xytext=offset, fontsize=8.2,
                        arrowprops=dict(arrowstyle="-", color="#777777", lw=0.8))

    ax.axhline(100 / 3, linestyle=":", color="#888888", linewidth=1.1)
    ax.text(valid_lat["plot_latency_ms"].min(), 35.5, "Chance (33.3%)",
            ha="left", fontsize=8.5, color="#666666")
    ax.set_xlabel("Inference Latency (ms / sample, batch size = 1)", fontsize=10)
    ax.set_ylabel("Test Accuracy (%)", fontsize=10)
    ax.set_ylim(28, 112)
    ax.set_title(f"Pareto Analysis: Test Accuracy vs. Latency\n({latency_subtitle})",
                 fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(title="Model / Compression", fontsize=8.5, loc="lower right", ncol=2, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def main():
    df, latency_subtitle = load_clean_experiments(EXP_CSV)
    plot_pareto_size(df, RESULTS_DIR / "pareto_accuracy_vs_size.png")
    plot_pareto_latency(df, latency_subtitle, RESULTS_DIR / "pareto_accuracy_vs_latency.png")


if __name__ == "__main__":
    main()
