# Edge Acoustic Sensing — Architectural & Design Decisions Explained

This document explains the reasoning behind every major technical choice in the **Edge Acoustic Sensing** project—linking the academic literature from Review-II, the hardware constraints of the ESP32, and practical deployment requirements.

---

## 1. Dataset Selection: Why **InsectSound1000**?

In Review-II, 15 papers were surveyed, surfacing several datasets: **InsectSound1000** (Branding et al., 2024), **InsectSet32** (Ali et al., 2026), **Stored Rice Pests** (Balingbing et al., 2024), and **Red Palm Weevil** datasets (Torky et al., 2023).

We selected **InsectSound1000** as our primary dataset for four reasons:
1. **Open-Access & Reproducible**: Published in *Scientific Data* (Nature Portfolio, 2024) and hosted openly on Zenodo, unlike many private lab datasets (e.g., Balingbing et al. 2024) that require special requests or are unavailable.
2. **Relevant Agricultural & Stored-Product Pests**: It includes real recordings of economically important pests (such as *Tribolium castaneum* — Red Flour Beetle, a major stored-grain pest; *Acanthoscelides obtectus* — Bean Weevil; and aphids) alongside clean/noisy conditions.
3. **Lab-to-Real Robustness**: Branding et al. (2023, 2024) specifically designed it to study **noise-robust insect detection** from lab to greenhouse, directly addressing the #1 research gap identified in Review-II Slide 5 (*"lack of real-world generalization"*).
4. **Extensibility**: Our loader (`src/data/dataset_loader.py`) uses a standard `data/raw/<class_name>/*.wav` layout, meaning any locally recorded MEMS microphone `.wav` files can be dropped in and trained alongside or instead of InsectSound1000 without changing code.

### Why Not InsectSet32 or Pure Synthetic Audio?
- **InsectSet32** covers 32 mostly singing/orthopteran insects (crickets, cicadas, katydids) recorded in varied field conditions, which is less aligned with *quiet feeding/movement sounds* of agricultural/stored-grain pests and harder to fit into a tiny ESP32 multi-class head.
- **Synthetic audio** (used in the 20% prototype) only verifies that the code runs; as noted on Slide 11, it yields an artificial 100% accuracy and cannot model real insect broadband clicks or substrate-borne vibrations. (We retain a `--sample-data` generator strictly for offline CI smoke tests.)

---

## 2. Audio Parameters & Feature Representation: Why **16 kHz Log-Mel Spectrograms (40 × 32)**?

| Parameter | PDF Prototype | Revised Plan | Reason for Change |
| :--- | :--- | :--- | :--- |
| **Sample Rate** | `22,050 Hz` | `16,000 Hz` | Matches standard I2S MEMS microphones (`INMP441`) cleanly, cuts buffer RAM by 27%, and still captures up to `8 kHz` (covering insect feeding clicks & wingbeats). |
| **Mel Bins (`n_mels`)** | `64` | `40` | Reduces input tensor size from `64 × 44 = 2,816` to `40 × 32 = 1,280` elements (**2.2× smaller**), drastically lowering ESP32 SRAM usage and FFT compute time. |
| **FFT / Hop** | `1024 / 512` | `512 / 512` | `512`-point FFT is power-of-2 hardware-friendly for ESP32 DSP (`esp-dsp`) and produces `32` frames per `1.0 s` window. |
| **Scaling** | `ref=np.max` | Fixed `[-80, 0] dB → [0, 1]` | `ref=np.max` normalizes each window independently, making silence look as loud as a pest click. Fixed dB clipping preserves absolute energy cues and is trivial to replicate in C++ on ESP32. |
| **Features** | Log-Mel | Log-Mel | Outperforms raw 1D waveforms on small datasets and retains richer high-frequency transient detail than low-order MFCCs (which discard fine spectral structure needed for insect clicks). |

---

## 3. Model Architecture: Why a **Compact Depthwise-Separable 2D CNN**?

In the literature review, models ranged from heavy transfer-learning backbones (**VGGish**, **YAMNet**, **MobileNet**) to classical ML (**MFCC + Random Forest / SVM**).

- **Why not VGGish / YAMNet?** VGGish (~72M parameters) and YAMNet (~3.7M parameters) exceed the ESP32's ~4 MB Flash and ~320–520 KB usable SRAM by orders of magnitude. They require cloud/Raspberry Pi hardware, defeating the *edge-only* goal.
- **Why not Random Forest / SVM?** While lightweight, classical ML relies on hand-crafted summary statistics (mean/var of MFCCs) that lose temporal-spectral localization of short insect feeding bursts.
- **Why Depthwise-Separable CNN + `GlobalAveragePooling2D`?**
  - The PDF prototype's `Flatten()` before `Dense(64)` creates **~258,000 weights** (~1 MB in float32) from a single dense layer.
  - Replacing `Flatten()` with `GlobalAveragePooling2D()` and using `DepthwiseConv2D` + `Conv2D(1x1)` drops total parameters to **< 25,000** (~25 KB in INT8!), cutting flash size by **~40×** and preventing overfitting on small datasets.

---

## 4. Quantization & Edge Fixes: Why **INT8 PTQ**?

The original PDF guide had two critical issues that would prevent real ESP32 execution:
1. **30 KB Tensor Arena OOM**: Unquantized `float32` activations for a `64 × 44 × 1` input with 16 filters require `62 × 42 × 16 × 4 bytes ≈ 166 KB` just for the first layer's output buffer—over 5× larger than `kTensorArenaSize = 30 * 1024`.
2. **Buffer Overflow Bug**: `for (int i = 0; i < input->bytes; i++) { input->data.f[i] = 0.5f; }` wrote 4× past the float buffer because `input->bytes` is in bytes, not elements.

By applying **Full Integer (INT8) Post-Training Quantization**:
- Activation buffers shrink by **4×** (`1 byte` per value instead of `4 bytes`).
- Combined with the `40 × 32` input, peak tensor arena fits comfortably inside **48–64 KB** of ESP32 SRAM.
- Inference speed on ESP32's Xtensa LX6/LX7 improves by **2–3×** using `int8` SIMD/MAC kernels in TFLite Micro.

---

## 5. Generalization Strategy: File-Level Splits & Noise Augmentation

A common pitfall in acoustic ML is **data leakage**: slicing a 60-second recording into 1-second overlapping chunks and then randomly calling `train_test_split()`. Adjacent overlapping chunks share 50% of the exact same audio, inflating test accuracy artificially.

- **Decision**: Always split by **source audio file** first, *then* slice into windows.
- **Noise Augmentation**: Mix real agricultural background noise (wind, fan, grain rustle) at controlled SNRs (`5–20 dB`) during training only, and evaluate test performance across SNR tiers (`20 dB`, `10 dB`, `5 dB`, `0 dB`) to prove real-world readiness for Review-III.

---

## 6. Two-Stage Verification: Laptop First → ESP32 (Wokwi & INMP441)

1. **Laptop First (`src/inference/laptop_predict.py`)**: Before flashing any microcontroller, we run the exact **INT8 `.tflite` model** on the laptop against unseen `.wav` files to verify classification accuracy, threshold tuning (`0.75`), and latency.
2. **Wokwi Simulation (`#define USE_I2S_MIC 0`)**: Validates the compiled TFLite Micro C++ firmware, tensor arena allocation, INT8 scaling, and GPIO 2 LED alert using exported `test_vectors.h` frames from the real test set.
3. **Physical Hardware (`#define USE_I2S_MIC 1`)**: Switches seamlessly to live 24-bit digital audio from an **INMP441 I2S MEMS** microphone, avoiding the analog ADC noise and Wi-Fi interference of electret microphones.
