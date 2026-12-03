"""
matlab/export_for_matlab.py

Export Gurbaj's frozen original-width CNN to a .mat file so
projection_matlab.m and quantization_matlab.m (in this same folder) can
rebuild the same network in MATLAB and compress it for comparison.

Weights are written in MATLAB's layouts:
    Conv1d     (out, in, k) -> convN_Weights (k, in, out), convN_Bias (out)
    BatchNorm  weight/bias  -> bnN_Scale / bnN_Offset,
               running stats -> bnN_TrainedMean / bnN_TrainedVariance
    Linear     (3, 96)      -> fc_Weights (3, 96), fc_Bias (3)
The MATLAB scripts reshape vectors to whatever orientation each layer
expects. The file also holds the normalization statistics and the
Python softmax outputs on the validation split, so MATLAB can check its
rebuilt network gives the same answers before compressing it.

Only needed again if the source model changes; the .mat in this folder
is already up to date.

Usage (from the repository root):

    python matlab/export_for_matlab.py
"""

import os
import sys
from pathlib import Path

import numpy as np
import scipy.io
import torch

sys.path.insert(0, os.getcwd())

from src.data import load_split  # noqa: E402
from src.cnn_1D.cnn_project import DEFAULT_CHECKPOINT, load_model  # noqa: E402

OUTPUT_DIR = Path(__file__).resolve().parent

CONV_INDEX = {1: 0, 2: 4, 3: 8, 4: 12}   # features.<i> of each conv block


def main():
    model, checkpoint = load_model(DEFAULT_CHECKPOINT)
    state = {key: value.double().numpy() for key, value in model.state_dict().items()}

    arrays = {}
    for block, index in CONV_INDEX.items():
        arrays[f"conv{block}_Weights"] = np.transpose(state[f"features.{index}.weight"], (2, 1, 0))
        arrays[f"conv{block}_Bias"] = state[f"features.{index}.bias"]
        bn = index + 1
        arrays[f"bn{block}_Scale"] = state[f"features.{bn}.weight"]
        arrays[f"bn{block}_Offset"] = state[f"features.{bn}.bias"]
        arrays[f"bn{block}_TrainedMean"] = state[f"features.{bn}.running_mean"]
        arrays[f"bn{block}_TrainedVariance"] = state[f"features.{bn}.running_var"]
    arrays["fc_Weights"] = state["classifier.3.weight"]
    arrays["fc_Bias"] = state["classifier.3.bias"]

    mean = float(checkpoint["train_mean"])
    std = float(checkpoint["train_std"])
    X_val, _ = load_split("val")
    inputs = torch.from_numpy(
        np.ascontiguousarray(((X_val - mean) / std)[:, None, :], dtype=np.float32)
    )
    with torch.inference_mode():
        probabilities = torch.softmax(model(inputs), dim=1).double().numpy()

    arrays.update({
        "train_mean": mean,
        "train_std": std,
        "class_names": np.array(checkpoint["class_names"], dtype=object),
        "python_val_probabilities": probabilities,
        "source_checkpoint": DEFAULT_CHECKPOINT.as_posix(),
        "parameters": sum(p.numel() for p in model.parameters()),
    })

    OUTPUT_DIR.mkdir(exist_ok=True)
    out_path = OUTPUT_DIR / f"{DEFAULT_CHECKPOINT.stem}.mat"
    scipy.io.savemat(out_path, arrays)

    reloaded = scipy.io.loadmat(out_path)
    assert reloaded["conv4_Weights"].shape == (5, 64, 96)
    assert reloaded["fc_Weights"].shape == (3, 96)
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1_000_000:.3f} MB)")


if __name__ == "__main__":
    main()
