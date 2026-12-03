"""
src/cnn_2D/cnn_2d_robustness.py

Runs the 2D spectrogram CNN through the same validation robustness suite as
every 1D model (Gurbaj's 20 fixed perturbations of the 27 validation windows:
noise at 20/15/10/5/0 dB x 3 draws, and shifts of +/-250 and +/-500 samples),
so its noise numbers can be compared directly with
results/combined_robustness.csv and results/projection_robustness.csv.

Preprocessing matches cnn_2d_train.py: global z-score with the train split's
mean/std, then a log-dB spectrogram (nperseg=256). Validation only.

Writes results/cnn_2d_robustness.csv.

Usage (from the repository root):

    python -m src.cnn_2D.cnn_2d_robustness
"""

import csv
from pathlib import Path

import numpy as np
import torch

from src.data import load_split
from src.cnn_1D.projection_robustness import build_conditions, describe
from src.cnn_2D.cnn_2d_model import TinySpecCNN, signals_to_spectrograms

CHECKPOINT = Path("cnn_outputs/cnn_2d_spec.pth")
OUTPUT_CSV = Path("results/cnn_2d_robustness.csv")
LABEL_MAP = {"Normal": 0, "InnerRaceFault": 1, "OuterRaceFault": 2}


def main():
    torch.set_num_threads(1)

    X_train, _ = load_split("train")
    mean, std = float(X_train.mean()), float(X_train.std())

    model = TinySpecCNN()
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True))
    model.eval()

    conditions, labels = build_conditions()
    targets = np.array([LABEL_MAP[label] for label in labels])

    rows = []
    for name, X in conditions.items():
        specs = signals_to_spectrograms((X - mean) / std)
        with torch.inference_mode():
            preds = model(torch.tensor(specs, dtype=torch.float32)).argmax(dim=1).numpy()
        kind, snr_db, realization, shift = describe(name)
        rows.append({
            "model": "2D CNN (Spectrogram)", "condition": name, "kind": kind,
            "snr_db": snr_db, "realization": realization, "shift": shift,
            "correct": int((preds == targets).sum()), "total": len(targets),
        })

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {OUTPUT_CSV}")
    print(f"{'Condition':<10}{'Accuracy':>10}")
    print(f"{'clean':<10}{rows[0]['correct'] / 27:>10.1%}")
    for snr in (20, 15, 10, 5, 0):
        hits = [r["correct"] for r in rows if r["snr_db"] == snr]
        print(f"{str(snr) + ' dB':<10}{sum(hits) / (27 * len(hits)):>10.1%}")
    shifts = [r["correct"] for r in rows if r["kind"] == "shift"]
    print(f"{'shifts':<10}{sum(shifts) / (27 * len(shifts)):>10.1%}")


if __name__ == "__main__":
    main()
