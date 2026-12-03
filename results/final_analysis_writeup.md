# Final Results Analysis, Trade-Offs, and Deployment Recommendations

## 1. One-Page Trade-Off Summary

All 1D CNN compression variants maintain **100.0% clean test accuracy** (102/102 windows) and **100.0% accuracy across all four circular time shifts** (±250 and ±500 samples). On an AWS EC2 `t3.micro` x86 CPU, full-width 1D CNN variants cluster around **~0.95–1.2 ms** and INT8 quantization is not faster than FP32—so the real separation between compression techniques appears in **shipped file size** and **5 dB noise robustness** (with the smaller-architecture **Micro 1D CNN** providing the only real x86 speedup at **0.422 ms**).

| Model / Technique | Shipped Size (MB) | Compression Ratio | EC2 Latency (ms) | Test Accuracy | 5 dB Noise Acc (Val) | 0 dB Noise Acc (Val) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Dense 1D CNN (Reference)** | 0.2148 | 1.0x | 0.945 | 100.0% | 98.8% | 66.7% |
| **Micro 1D CNN (Trained Small)** | 0.0136 | 15.7x | 0.422 | 100.0% | 98.8% | 69.1% |
| **INT8 Quantization** | 0.0593 | 3.6x | 1.187 | 100.0% | 98.8% | 66.7% |
| **Micro + INT8** | 0.0079 | 27.2x | 0.617 | 100.0% | 97.5% | 69.1% |
| **Projection 10% (Clean)** | 0.0577 | 3.7x | Not in EC2 run | 100.0% | 82.7% | 64.2% |
| **Projection 10% (Augmented)** | 0.0577 | 3.7x | Not in EC2 run | 100.0% | 95.1% | 64.2% |
| **Projection 10% (Aug) + INT8** | 0.0212 | 10.1x | 1.881 | 100.0% | 95.1% | 64.2% |
| **Pruning 90% (Unstructured)** | 0.0262 | 8.2x | 1.020 | 100.0% | 84.0% | 66.7% |
| **Pruning 97% (Unstructured)** | 0.0120 | 17.9x | 1.019 | 100.0% | 69.1% | 50.6% |
| **Pruned 97% + INT8 (Sparse)** | 0.0052 | 41.3x | 2.241 | 100.0% | 60.5% | 42.0% |
| **2D CNN (Spectrogram)** | 0.0385 | — | 1.032 | 100.0% | 98.8% | 93.8% |
| **SVM Baseline (12 Features)** | 0.0050 | — | 0.824† | 98.0% | N/A | N/A |

*Notes:*
- `results/tradeoff_summary.csv` (not the `latency_ms_per_sample` column of `results/experiments.csv`) holds the final benchmark numbers.
- Compression ratio is `0.214793 MB / shipped_size_mb` (blank for SVM and 2D CNN, which are separate model families).
- All 5 dB and 0 dB noise numbers (including the 2D CNN) were evaluated on the same 27-window validation noise suite (mean of 3 Gaussian noise draws).
- INT8 models ran on PyTorch's ARM-oriented `qnnpack` backend, so the x86 INT8 latencies above are pessimistic compared to native INT8 hardware.
- `†` SVM latency measures `SVC.predict()` alone and excludes 12-feature extraction time (~4–8 ms/sample).

![Pareto Accuracy vs. Size](pareto_accuracy_vs_size.png)
![Pareto Accuracy vs. Latency](pareto_accuracy_vs_latency.png)
![Noise Robustness](robustness_accuracy_vs_noise.png)

---

## 2. Which Technique for Which Device?

On an x86 CPU, full-width 1D CNN compression does not speed up inference and INT8 is slower than FP32 (on the `qnnpack` backend), so the choice depends on **flash memory budget, noise environment, and whether retraining a smaller architecture is allowed**:

- **Ultra-constrained microcontroller (≤ 10 KB flash, general embedded use) → Micro + INT8 (7.9 KB, 27.2x smaller, 0.62 ms on EC2):** The best sub-10 KB model. It stays faster than the full-width dense CNN (`0.95 ms`) and holds **97.5% accuracy at 5 dB SNR** (69.1% at 0 dB). By contrast, **Pruned 97% + INT8 (5.2 KB, 41.3x smaller)** drops to **60.5% at 5 dB** and unpacks back to dense weights in RAM at runtime. Only pick Pruned 97% + INT8 if every kilobyte of flash is strictly capped and operating SNR stays ≥ 15 dB.
- **Small embedded MCU (10–25 KB flash, best overall speed + robustness) → Micro 1D CNN (13.6 KB, 15.7x, 0.42 ms on EC2) or Projected 10% (Aug) + INT8 (21.2 KB, 10.1x, 1.88 ms):** Use **Micro 1D CNN** if training from scratch is possible—it is the **fastest 100%-accurate model on EC2** (2.2x faster than the dense 1D CNN), ships as a plain `.pth` file, and matches full dense noise resilience (**98.8% at 5 dB**, **69.1% at 0 dB**). If compressing an *existing* pre-trained 1D CNN without redesigning it, use **Projected 10% (Augmented) + INT8** (**95.1% at 5 dB**).
- **Drop-in compression with zero retraining (≤ 60 KB flash, ARM/DSP edge targets) → Static INT8 Quantization (59.3 KB, 3.6x, 1.19 ms):** Requires only calibration on training windows, preserves full dense noise resilience (**98.8% at 5 dB**), and unlocks native INT8 acceleration on ARM/DSP hardware even though x86 (`qnnpack`) sees no speedup.
- **High-noise industrial environment (0–5 dB SNR, FFT/DSP capable) → 2D Spectrogram CNN (38.5 KB, 1.03 ms including STFT):** Distributes broadband noise across frequency bins while preserving fault harmonics down to 0 dB (**98.8% at 5 dB** and **93.8% at 0 dB** on the same 27-window validation suite).

---

## 3. MATLAB Cross-Check

The dense 1D CNN was rebuilt in MATLAB from the exported reference weights and matches PyTorch (validation probabilities within 1.4e-9, 50,819 parameters in both). On that network:

- **Projection:** MATLAB's `compressNetworkUsingProjection` (activation-based, `neuronPCA`), compressed to the same parameter counts as the five Python projection levels and fine-tuned with the same settings, scores **100% test accuracy at every level**, matching Python. Before fine-tuning it holds 100% validation accuracy down to the 5% level, where Python's weight-SVD projection drops to 33%.
- **INT8:** MATLAB's `dlquantizer` keeps **100% test accuracy** (identical predictions to FP32) with **4.0x** less parameter memory, consistent with the Python INT8 model (100%, 3.6x smaller file).

Details: [projection_writeup.md](projection_writeup.md#matlab-comparison); scripts in `matlab/`, results in `results/matlab/`.

---

## 4. Limitations

- **Single laboratory test rig:** All recordings come from one controlled bearing test rig; 100% clean test accuracy does not prove generalization to different machines, loads, or field sensors.
- **Small validation set (27 windows):** Model selection and the shared noise robustness suite rely on 27 validation windows (9 per class). A single misclassified window shifts accuracy by ~3.7 percentage points, explaining minor non-monotonic fluctuations (e.g., 95% vs. 97% pruning at 5 dB).
- **Possible recording-level leakage across splits:** Diagnostics found no exact duplicate windows or matching 64-sample segments across splits, but original recording IDs and split-creation metadata are unavailable—so windows from the same continuous recording may appear across train, validation, and test splits.
- **Synthetic noise only:** Robustness tests used stationary additive white Gaussian noise and circular shifts rather than non-stationary industrial interference, variable shaft speeds, or sensor drift.
- **Timing gaps, non-native INT8 backend, & unpacked sparsity:** The EC2 `t3.micro` timings span two sessions, omit the plain Projection models, and ran INT8 on the ARM-oriented `qnnpack` backend (making x86 INT8 latencies pessimistic); sparse pruning saves flash/transfer size only (weights unpack to dense tensors in memory for inference).

---

## 5. Reproducing

```bash
python results/final_pareto_plot.py
python results/robustness_plot.py
python results/build_tradeoff_table.py
```
