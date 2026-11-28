# Edge Acoustic Sensing — Master Task List (Review-II → Review-III)

> **Project**: ML-Enabled Acoustic Sensing for Agricultural Pest Identification  
> **Current Status**: 20% Complete (Review-II Baseline) → **Target**: 100% Complete (Review-III)

---

## Phase 0: Environment & Documentation Setup
- [x] Review existing project guide (`Edge Acoustic Sensing - Complete Project Guide.pdf`) and Review-II presentation (`Edge_Acoustic_AI_Review-II_SMEC_v2-1.pptx`)
- [x] Audit local Python environment and identify PDF prototype bugs (`input->bytes` overflow, 30 KB arena OOM, OCR typos)
- [x] Create `TASK.md` and `EXPLANATION.md` in the project repository
- [x] Set up Python 3.11 virtual environment (`~/.venvs/acoustic_ai` in WSL Ubuntu) with `tensorflow-cpu`, `librosa`, `scikit-learn`, `soundfile`, `matplotlib`, `pytest`

## M1: Finalise Pest Classes & Acoustic Recording Setup
- [x] Select target pest classes from **InsectSound1000** (*Tribolium castaneum*, *Acanthoscelides obtectus*, *Aphid / Myzus*, + `Background/Noise`)
- [x] Define audio acquisition parameters (`16,000 Hz` sample rate, 16-bit mono PCM, `1.0 s` window)
- [ ] Document hardware BOM: `ESP32 DevKit v1` + `INMP441` I2S MEMS Microphone + alert LED + power supply

## M2: Collect & Label Real Acoustic Dataset
- [ ] Download/curate real pest recordings from **InsectSound1000** (Zenodo) into `data/raw/<class>/`
- [ ] Collect/add real agricultural & storage background noise samples (wind, fan, grain rustling, silence)
- [ ] (Optional) Record supplemental local pest samples using INMP441 / PC mic for domain adaptation
- [x] Implement file-level stratified Train / Val / Test split (`70% / 15% / 15%`) with zero segment leakage

## M3: Preprocess Audio & Generate Spectrograms
- [x] Implement DC-offset removal + high-pass filter (`> 100 Hz`)
- [x] Implement `1.0 s` windowing (`50%` overlap for training, `0%` for test) and amplitude normalization
- [x] Generate `40 × 32 × 1` Log-Mel Spectrograms (`n_mels=40`, `n_fft=512`, `hop_length=512`)
- [x] Add data augmentation pipeline (additive SNR noise, time-shift, SpecAugment frequency/time masking)

## M4: Train & Evaluate Final CNN
- [x] Build lightweight edge-ready 2D CNN (`DepthwiseConv2D` + `GlobalAveragePooling2D`, `< 25K` params)
- [x] Train with class weights, `EarlyStopping`, and `ReduceLROnPlateau`
- [x] Evaluate on unseen real test recordings: Accuracy, Precision, Recall, F1-score
- [x] Generate Confusion Matrix, training curves, and SNR robustness table (`20 dB` down to `0 dB`)
- [x] Run full training on InsectSet32 (4 real species + background) and verify laptop inference (`src/inference/laptop_predict.py`)

## M5: Optimise Model for Edge Device
- [x] Convert Keras model to **INT8 Quantized TFLite** using representative spectrogram dataset
- [x] Verify INT8 vs. Float32 accuracy drop is `< 2%` on real dataset (`92.18%` INT8 vs `91.62%` Float32, `+0.56%` delta)
- [x] Measure model flash footprint (`14.90 KB < 100 KB`) and peak tensor arena RAM (`< 64 KB`)
- [x] Export C header `model.h` (`alignas(8) const unsigned char pest_cnn_model[]`)

## M6: Integrate Sensor, Edge Hardware & Mechanical Enclosure
- [x] Implement `esp32_acoustic_sensing.ino` with fixed tensor indexing, INT8 quantization/dequantization, and `kTensorArenaSize`
- [ ] Validate in **Wokwi** simulation (`diagram.json` + injected real test spectrogram headers)
- [ ] Wire physical **INMP441 I2S MEMS** microphone to ESP32 and verify live audio capture
- [ ] Design & fabricate acoustic-friendly mechanical enclosure (mesh wind-screen + vibration-damped mount)

## M7: Perform Complete Prototype Testing
- [ ] Run end-to-end latency benchmark on ESP32 (capture → spectrogram → CNN inference → LED alert)
- [ ] Test false-positive rate in noisy storage/field conditions
- [ ] Validate detection accuracy on live/played-back unseen pest sounds

## M8: Analyse Results & Prepare Final Documentation
- [ ] Compile Review-III presentation with confusion matrices, hardware photos, and latency/memory benchmarks
- [ ] Document system limitations (closed-set classes, SNR floor) and future scope (on-device TinyML wake-word, LoRaWAN/MQTT IoT alerts)
