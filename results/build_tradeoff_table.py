"""
results/build_tradeoff_table.py

Builds results/tradeoff_summary.csv from the logged experiments and robustness CSVs.

Usage (from the repository root):
    python results/build_tradeoff_table.py
"""

from pathlib import Path
import numpy as np
import pandas as pd

RESULTS_DIR = Path(__file__).parent if "__file__" in globals() else Path("results")
EXP_CSV = RESULTS_DIR / "experiments.csv"
COMB_ROB_CSV = RESULTS_DIR / "combined_robustness.csv"
PROJ_ROB_CSV = RESULTS_DIR / "projection_robustness.csv"
OUT_CSV = RESULTS_DIR / "tradeoff_summary.csv"

REF_SIZE_MB = 0.214793          # Dense 1D CNN reference (experiment_id = 1)
DUPLICATE_DENSE_IDS = {6, 23, 25, 31}

# Single-machine EC2 (t3.micro) mean latencies (ms/sample, batch=1).
# Models missing or invalid in the EC2 run (the 10 final Projection models)
# are omitted to avoid mixing hardware.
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


def get_rob_pct(source_df, mask, snr_db):
    sub = source_df[mask & (source_df["kind"] == "noise")].copy()
    sub["snr_db"] = sub["snr_db"].astype(int)
    return f"{sub[sub['snr_db'] == snr_db]['accuracy'].mean() * 100:.1f}%"


def dataframe_to_markdown(table_df):
    headers = list(table_df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in table_df.iterrows():
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    return "\n".join(lines)


def main():
    # keep_default_na=False prevents pandas from converting "None" to NaN
    df_raw = pd.read_csv(EXP_CSV, keep_default_na=False)
    for col in ("experiment_id", "accuracy_test", "model_size_mb", "latency_ms_per_sample"):
        df_raw[col] = pd.to_numeric(df_raw[col], errors="coerce")

    df = df_raw[~df_raw["experiment_id"].isin(DUPLICATE_DENSE_IDS)].copy()

    # Leave SVM and 2D CNN blank since they are not compressed from the 1D CNN
    if "compression_ratio" not in df.columns:
        df["compression_ratio"] = df.apply(
            lambda r: np.nan
            if r["model"] in ("SVM", "2D CNN (Spectrogram)")
            else REF_SIZE_MB / r["model_size_mb"],
            axis=1,
        )
    else:
        df["compression_ratio"] = pd.to_numeric(df["compression_ratio"], errors="coerce")

    csv_has_unified_ec2 = df["notes"].str.contains("one session", case=False).sum() > 20
    df["plot_latency_ms"] = (
        df["latency_ms_per_sample"]
        if csv_has_unified_ec2
        else df["experiment_id"].map(EC2_LATENCY_MS)
    )

    comb_rob = pd.read_csv(COMB_ROB_CSV, keep_default_na=False)
    proj_rob = pd.read_csv(PROJ_ROB_CSV, keep_default_na=False)

    # 2D CNN noise accuracy uses the same 27-window validation suite (results/cnn_2d_robustness.csv)
    specs = [
        ("Dense 1D CNN (Reference)",     1,  comb_rob, comb_rob["model"] == "Dense reference", None),
        ("Micro 1D CNN (Trained Small)", 2,  comb_rob, comb_rob["model"] == "Micro", None),
        ("INT8 Quantization",            24, comb_rob, comb_rob["model"].str.startswith("INT8"), None),
        ("Micro + INT8",                 40, comb_rob, comb_rob["model"] == "Micro + INT8", None),
        ("Projection 10% (Clean)",       28, proj_rob, (proj_rob["model"] == "clean") & (proj_rob["keep"] == 0.1), None),
        ("Projection 10% (Augmented)",   34, proj_rob, (proj_rob["model"] == "augmented") & (proj_rob["keep"] == 0.1), None),
        ("Projection 10% (Aug) + INT8",  39, comb_rob, comb_rob["model"] == "Projected 10% + INT8", None),
        ("Pruning 90% (Unstructured)",   10, comb_rob, comb_rob["model"] == "Pruned 90%", None),
        ("Pruning 97% (Unstructured)",   15, comb_rob, comb_rob["model"] == "Pruned 97%", None),
        ("Pruned 97% + INT8 (Sparse)",   38, comb_rob, comb_rob["model"] == "Pruned 97% + INT8", None),
        ("2D CNN (Spectrogram)",         37, None, None, ("98.8%", "93.8%")),
        ("SVM Baseline (12 Features)",   0,  None, None, ("N/A", "N/A")),
    ]
    
    rows = []
    for name, exp_id, rob_df, rob_mask, override_rob in specs:
        match = df[df["experiment_id"] == exp_id]
        if match.empty:
            continue
        r = match.iloc[0]

        ratio_str = "—" if pd.isna(r["compression_ratio"]) else f"{r['compression_ratio']:.1f}x"
        lat_str = "Not in EC2 run" if pd.isna(r["plot_latency_ms"]) else f"{r['plot_latency_ms']:.3f}"

        if override_rob is not None:
            rob_5db, rob_0db = override_rob
        else:
            rob_5db = get_rob_pct(rob_df, rob_mask, 5)
            rob_0db = get_rob_pct(rob_df, rob_mask, 0)

        rows.append({
            "Model / Technique": name,
            "Shipped Size (MB)": f"{r['model_size_mb']:.4f}",
            "Compression Ratio": ratio_str,
            "EC2 Latency (ms)": lat_str,
            "Test Accuracy": f"{r['accuracy_test'] * 100:.1f}%",
            "5 dB Noise Acc (Val)": rob_5db,
            "0 dB Noise Acc (Val)": rob_0db,
        })

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(OUT_CSV, index=False)
    print(f"Wrote {OUT_CSV}\n")
    print(dataframe_to_markdown(summary_df))


if __name__ == "__main__":
    main()
