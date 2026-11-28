# Edge Acoustic Sensing — Agricultural Pest Identification

An end-to-end **TinyML / Edge Sensing** system that captures insect acoustic signatures, converts them into compact `40 × 32` Log-Mel Spectrograms, and classifies them locally on an **ESP32** microcontroller (or on a laptop) using an **INT8-quantized Depthwise-Separable 2D CNN** (`14.90 KB`).

---

## Key Results (InsectSet32 Real Recordings)
- **Classes (5)**: `Chorthippusbiguttulus`, `Grylluscampestris`, `Nemobiussylvestris`, `Tettigoniaviridissima`, and `background`
- **Keras Float32 Test Accuracy**: **91.62%** (`weighted F1: 0.9101`)
- **TFLite INT8 Test Accuracy**: **92.18%** (`weighted F1: 0.9170`, `+0.56%` quantization delta)
- **Model Footprint**: **14.90 KB** (`15,256 bytes` in Flash, `< 64 KB` SRAM tensor arena)
- **Open-Set Unknown Insect Detection**: Flags unseen insect species as `unknown_insect` using confidence gating (`< 75%`) and normalized Shannon entropy (`> 0.45`).

---

## Repository Structure
```text
acoustic_ai/
├── models/
│   ├── pest_model_int8.tflite        # Pre-trained INT8 TFLite model (14.90 KB)
│   ├── pest_cnn.keras                # Keras Float32 model
│   └── class_names.json              # Class label mapping
├── firmware/esp32_acoustic_sensing/
│   ├── esp32_acoustic_sensing.ino         # ESP32 TFLite Micro firmware (Wokwi & INMP441 I2S)
│   ├── model.h                       # C-array of pest_model_int8.tflite
│   ├── test_vectors.h                # Real quantized test frames for Wokwi
│   ├── diagram.json                  # Wokwi circuit wiring
│   ├── wokwi.toml                    # Wokwi config
│   └── platformio.ini                # PlatformIO build config
├── src/
│   ├── config.py                     # Audio & model hyperparameters
│   ├── data/dataset_loader.py        # Leak-free file-level dataset splitter
│   ├── features/preprocess.py        # High-pass filter, 1.0s windowing, Log-Mel + SpecAugment
│   ├── model/cnn_model.py            # Compact Depthwise-Separable 2D CNN
│   ├── model/train.py                # Training pipeline
│   ├── model/evaluate.py             # Float32 vs INT8 evaluation & confusion matrices
│   ├── export/export_tflite.py       # INT8 PTQ + C-header generator
│   └── inference/laptop_predict.py   # File-level laptop inference (.wav -> single prediction)
├── tests/test_pipeline.py            # Pytest unit tests
├── results/                          # Training curves & confusion matrices
├── WINDOWS_INSTRUCTIONS.md           # Step-by-step Windows setup & usage guide
├── EXPLANATION.md                    # Architectural & dataset rationale
└── TASK.md                           # Milestone checklist
```

---

## Quick Start

### 1. Run Pre-Trained Model on Windows
See [WINDOWS_INSTRUCTIONS.md](WINDOWS_INSTRUCTIONS.md) for full step-by-step instructions to clone, install dependencies, and classify `.wav` files on Windows.

```powershell
python src/inference/laptop_predict.py path\to\insect_sound.wav
```

### 2. Run on ESP32 / Wokwi
Open `firmware/esp32_acoustic_sensing/` in **Wokwi** or **PlatformIO**:
- `#define USE_I2S_MIC 0`: Runs Wokwi simulation using `test_vectors.h`.
- `#define USE_I2S_MIC 1`: Captures live audio from an **INMP441** I2S MEMS microphone and triggers GPIO 2 LED on pest/unknown-insect detection.

### 3. Retrain on InsectSet32
Download `Orthoptera.zip` from Zenodo (`https://zenodo.org/records/7072196`), extract species folders into `data/raw/<class_name>/*.wav`, and run:
```bash
python src/model/train.py --epochs 40
python src/export/export_tflite.py --verify
python src/model/evaluate.py
```
