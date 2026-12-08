# Smarter Devices, Smaller Models: Unlocking Embedded AI Through Efficient Compression

**Break Through Tech AI Studio × MathWorks | Fall 2026**  
**Task:** Three-class bearing-fault diagnosis from vibration signals, with accuracy–size–latency trade-off analysis for embedded AI.

This team project investigates how well machine-learning models can identify healthy and faulty rolling-element bearings while reducing the storage and computational demands of inference. We built classical and deep-learning classifiers, applied three compression techniques (alone and combined), measured them under a shared noise suite on the same CPU host, and cross-checked projection and INT8 in MATLAB. The goal is to inform embedded deployment decisions—not to claim that a model has already been deployed on a microcontroller.

> **Repository status (December 2026):** Challenge work is complete on `main`. All tracked GitHub issues are closed and the November/December merge PRs are merged. Authoritative numbers live in [`results/tradeoff_summary.csv`](results/tradeoff_summary.csv) and [`results/final_analysis_writeup.md`](results/final_analysis_writeup.md). Older branch-only READMEs and some rows in `results/experiments.csv` are historical; prefer the trade-off summary for final comparisons.

---

### Team Members

| Name | GitHub | Contributions |
|---|---|---|
| Gurbaj Singh | [@gurbaj8226](https://github.com/gurbaj8226) | Global-versus-per-window standardization; PyTorch 1D CNN and micro CNN; architecture/augmentation study; shared noise robustness suite |
| Sabina Ruzieva | [@sabinova](https://github.com/sabinova) | Waveform/augmentation analysis; low-rank projection; MATLAB projection/INT8 cross-check; team coordination |
| Farheen Nashaat | [@farheen07456](https://github.com/farheen07456) | Frequency-domain and spectrogram analysis; 2D spectrogram CNN; final trade-off analysis and recommendations |
| Tule Achor | [@achoroj3](https://github.com/achoroj3) | Twelve signal features and SVM baseline; AWS EC2 CPU timing of the final model set |
| Aigerim Zhadikbay | [@aigerim444](https://github.com/aigerim444) | Experiment-log/Pareto scaffolding; unstructured/structured pruning; sparse packaging; combined prune+INT8 |
| Venya Goyal | [@Venya07](https://github.com/Venya07) | Shared data/metrics utilities; post-training static INT8 quantization; micro+INT8 packaging |
| Leo | [@leowuniv](https://github.com/leowuniv) | Dataset audit and data card; measurement guide; environment/docs support |

---

## Project Highlights

- **Models:** 12-feature SVM (98% test), frozen dense 1D CNN reference (50,819 params, 100%), micro 1D CNN (923 params, 100%), and 2D spectrogram CNN (100%).
- **Compression (all keep 100% clean test accuracy):** unstructured pruning (up to 97% removed → 12.0 KB), static INT8 (59.3 KB, 3.6×), low-rank projection (10% rank → 57.7 KB), and combinations down to **5.2 KB (41×)** for pruned 97% + INT8.
- **Fair comparison:** same AWS EC2 `t3.micro` host for latency; same 27-window validation noise suite (mean of 3 draws) for every compressed model, including the 2D CNN.
- **Noise robustness is the real separator:** heavy pruning loses accuracy at 5 dB; training with noise protects projection (95% vs 83% at 5 dB); the 2D CNN keeps ~94% at 0 dB.
- **MATLAB cross-check:** rebuilt CNN matches PyTorch; MATLAB projection and `dlquantizer` INT8 both keep 100% test accuracy after fine-tuning / calibration ([`matlab/`](matlab/), [`results/matlab/`](results/matlab/)).

---

## Setup and Installation

### 1. Clone and install

Use Python 3 with `venv` and [`requirements.txt`](requirements.txt) (NumPy, SciPy, pandas, scikit-learn, Matplotlib, PyTorch):

```bash
git clone https://github.com/Break-Through-Tech/MathWorks-1C-unlocking-embedded-ai-through-efficient-compression.git
cd MathWorks-1C-unlocking-embedded-ai-through-efficient-compression
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell:
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Install Jupyter separately if you want the notebooks (`python -m pip install jupyter`). PyTorch builds and INT8 backends depend on platform. Dependencies are not version-pinned.

### 2. Load data and classical baseline

[`data/`](data/) has `train.mat`, `val.mat`, and `test.mat` (no external download). From the repo root:

```bash
python -c "from src.data import load_all_splits; print({k: v[0].shape for k, v in load_all_splits().items()})"
```

SVM feature build / train (scripts use relative paths under `src/`):

```bash
cd src
python build_features.py
python build_model.py
cd ..
```

### 3. CNN smoke check and result tables (on `main`)

```bash
python -m src.cnn_1D.cnn_smoke_test
python results/build_tradeoff_table.py
python results/final_pareto_plot.py
python results/robustness_plot.py
```

Training, pruning, quantization, projection, and EC2 timing scripts live under [`src/cnn_1D/`](src/cnn_1D/) and [`src/cnn_2D/`](src/cnn_2D/). Packaged models and intermediate logs are under [`cnn_outputs/`](cnn_outputs/) where present. MATLAB Online scripts: [`matlab/`](matlab/).

---

## Project Overview

Part of the **Break Through Tech AI Studio** fellowship with **MathWorks**. The [challenge brief](Challenge-Project-Overview.md) asks for a deep-learning fault-diagnosis model, analysis of **accuracy, inference speed, and memory/storage**, and **at least two compression techniques** with documented trade-offs—all of which this repo now covers.

Bearings fail often in motors and rotating equipment. Detecting inner- and outer-race faults from vibration can support condition monitoring. For embedded use, accuracy alone is not enough: storage, compute, and latency matter. We compare modeling and compression strategies against those constraints on an offline laboratory dataset.

---

## Data

**Dataset:** [Rolling Element Bearing Fault Diagnosis](data/README.md) (Eric Bechhoefer), MATLAB `.mat` files resampled to **48,828 Hz**, **5,000-sample windows**, three balanced classes, fixed splits:

| Split | Windows | Normal | InnerRaceFault | OuterRaceFault |
|---|---:|---:|---:|---:|
| Train | 393 | 131 | 131 | 131 |
| Validation | 27 | 9 | 9 | 9 |
| Test | 102 | 34 | 34 | 34 |
| **Total** | **522** | **174** | **174** | **174** |

The [data card](notebooks/1_data-card.md) confirms shapes, labels, and no NaN/Inf or exact duplicate windows. It does **not** prove that windows from different splits came from independent source recordings.

**Preprocessing:** global z-score from the clean training split (see [standardization study](notebooks/05_standardization_study.ipynb)). Training-only augmentation used circular shifts and moderate Gaussian noise. Exploration notebooks are in [`notebooks/`](notebooks/).

---

## Models and Compression

### Models

| Model | Input | Size | Test accuracy | Notes |
|---|---|---:|---:|---|
| SVM (12 features) | Hand-crafted features | 5.0 KB | 98.0% | Feature extraction adds ~4–8 ms (not in predict-only timing) |
| Dense 1D CNN (reference) | Raw window · 50,819 params | 214.8 KB | 100% | Frozen after 30-run study; start of all 1D compression |
| Micro 1D CNN | Same design, 923 params | 13.6 KB | 100% | Trained small from scratch (not a compressed reference) |
| 2D spectrogram CNN | 129×22 log-dB spectrogram | 38.5 KB | 100% | Latency includes STFT |

### Compression techniques

| Technique | What we did | Headline result |
|---|---|---|
| **Unstructured / structured pruning** | Drop small weights or whole filters; fine-tune; sparse on-disk format | Unstructured 97%: 12.0 KB, 100% test; cliffs at 99%. Structured breaks earlier. No reliable CPU speedup (weights unpack dense at run time). |
| **Static INT8 quantization** | Fuse Conv–BN–ReLU; calibrate; 8-bit inference | 59.3 KB (3.6×), 100% test, same noise robustness as FP32; no retraining |
| **Low-rank projection** | Truncated SVD on the two largest conv layers; short fine-tune | 10% rank: 57.7 KB (3.7×), 100% test; noise robustness depends on training with noise |
| **Combined** | Prune/project/micro + INT8 | Smallest: pruned 97% + INT8 **5.2 KB (41×)**; strongest small robust pick: micro + INT8 **7.9 KB** |

---

## Results and Key Findings

Authoritative table: [`results/tradeoff_summary.csv`](results/tradeoff_summary.csv). Narrative and device recommendations: [`results/final_analysis_writeup.md`](results/final_analysis_writeup.md).

| Model / Technique | Shipped size | Ratio | EC2 latency | Test | 5 dB noise (val) | 0 dB noise (val) |
|---|---:|---:|---:|---:|---:|---:|
| Dense 1D CNN (reference) | 214.8 KB | 1.0× | 0.95 ms | 100% | 98.8% | 66.7% |
| Micro 1D CNN | 13.6 KB | 15.7× | 0.42 ms | 100% | 98.8% | 69.1% |
| INT8 quantization | 59.3 KB | 3.6× | 1.19 ms | 100% | 98.8% | 66.7% |
| Micro + INT8 | 7.9 KB | 27.2× | 0.62 ms | 100% | 97.5% | 69.1% |
| Projection 10% (trained with noise) | 57.7 KB | 3.7× | not timed | 100% | 95.1% | 64.2% |
| Projection 10% + INT8 | 21.2 KB | 10.1× | 1.88 ms | 100% | 95.1% | 64.2% |
| Pruning 97% | 12.0 KB | 17.9× | 1.02 ms | 100% | 69.1% | 50.6% |
| Pruned 97% + INT8 | 5.2 KB | 41.3× | 2.24 ms | 100% | 60.5% | 42.0% |
| 2D spectrogram CNN | 38.5 KB | — | 1.03 ms | 100% | 98.8% | 93.8% |
| SVM (12 features) | 5.0 KB | — | 0.82 ms* | 98.0% | n/a | n/a |

\*SVM latency is `predict` only (excludes feature extraction). INT8 timings used PyTorch’s ARM-oriented `qnnpack` backend on an x86 EC2 host (pessimistic for INT8 speed). Plain projected models were not timed on EC2.

**Main findings**

1. Clean test accuracy does not pick a winner—almost every model is 100% on this lab split.
2. Compression can shrink the reference by up to **~41×** without losing clean accuracy; **noise robustness** is where methods diverge.
3. On this x86 CPU, full-width compression does not speed inference up; only a **smaller network** (micro) is clearly faster (~2.2×).
4. Device pick depends on flash budget and noise: micro + INT8 for tiny MCUs; INT8 alone when retraining is impossible; 2D CNN when the plant is very noisy and an FFT is acceptable.

**MATLAB:** rebuilt CNN matches PyTorch (validation probs within 1.4e-9). MATLAB projection and INT8 keep 100% test accuracy; see [`results/projection_writeup.md`](results/projection_writeup.md#matlab-comparison).

---

## Limitations

- One controlled laboratory test rig; 100% clean accuracy does not prove cross-machine generalization.
- Small validation set (27 windows) for model selection and the shared noise suite.
- Recording IDs are unavailable—windows from the same continuous recording may appear across splits.
- Noise is synthetic (AWGN + shifts), not real plant interference.
- Timings are on a cloud x86 CPU (two EC2 sessions), not a microcontroller; sparse models unpack dense at run time; INT8 backend was non-native on x86.

---

## Technical Documentation

| Resource | Location |
|---|---|
| Challenge brief | [`Challenge-Project-Overview.md`](Challenge-Project-Overview.md) |
| Final trade-offs and recommendations | [`results/final_analysis_writeup.md`](results/final_analysis_writeup.md) · [`results/tradeoff_summary.csv`](results/tradeoff_summary.csv) |
| Measurement protocol | [`measurement-guide.md`](measurement-guide.md) · [`src/metrics.py`](src/metrics.py) |
| 1D CNN protocol / freeze notes | [`docs/`](docs/) |
| Pruning / projection / combined write-ups | [`results/pruning_writeup.md`](results/pruning_writeup.md) · [`results/projection_writeup.md`](results/projection_writeup.md) · [`results/combined_writeup.md`](results/combined_writeup.md) |
| MATLAB scripts and CSVs | [`matlab/`](matlab/) · [`results/matlab/`](results/matlab/) |
| Experiment log (historical + merged rows) | [`results/experiments.csv`](results/experiments.csv) |
| Charts | [`results/pareto_accuracy_vs_size.png`](results/pareto_accuracy_vs_size.png) · [`results/pareto_accuracy_vs_latency.png`](results/pareto_accuracy_vs_latency.png) · [`results/robustness_accuracy_vs_noise.png`](results/robustness_accuracy_vs_noise.png) |

---

## What Remains (optional tidy-up, not challenge blockers)

- Delete or archive stale remote feature branches once the team agrees (many predate the November merge into `main`).
- Pin dependency versions if someone needs bit-for-bit environment recreation.
- Refresh older folder READMEs under `src/cnn_1D/` / `src/cnn_2D/` that still describe early “pending” work.
- On-device flash/RAM/latency measurement on a real microcontroller, and tests with real plant noise / other machines.

---

## License

The **dataset** is attributed to Eric Bechhoefer under **[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)**; see [`data/README.md`](data/README.md). **No separate repository-wide source-code license is declared.** Do not assume the dataset license covers the team’s code.

---

## References

- [MathWorks AI Studio Challenge Overview](Challenge-Project-Overview.md)
- [Rolling Element Bearing Fault Diagnosis Using Deep Learning (MathWorks)](https://www.mathworks.com/help/predmaint/ug/rolling-element-bearing-fault-diagnosis-using-deep-learning.html)
- [PyTorch pruning tutorial](https://docs.pytorch.org/tutorials/intermediate/pruning_tutorial.html)
- [PyTorch quantization docs](https://docs.pytorch.org/docs/stable/quantization.html)

---

## Acknowledgements

We thank **MathWorks** for sponsoring the AI Studio challenge; **Shanmukh Srinivas**, our MathWorks Challenge Advisor; **Rashidah Carr**, our Break Through Tech AI Studio Coach; and the **Break Through Tech AI** program. We also acknowledge **Eric Bechhoefer** for the underlying bearing-fault data.
