"""Run INT8 TFLite pest detection on .wav files directly on your laptop (file-level aggregation)."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.config import (
    ALERT_CONFIDENCE_THRESHOLD,
    MODELS_DIR,
    SAMPLE_RATE,
    WINDOW_SAMPLES,
)
from src.features.preprocess import (
    audio_to_log_mel,
    load_and_clean_audio,
    slice_audio_windows,
)


def predict_wav(
    wav_path: Path,
    tflite_path: Path = MODELS_DIR / "pest_model_int8.tflite",
    per_window: bool = False,
) -> None:
    """Classify an entire .wav file by averaging INT8 TFLite probabilities across all 1.0s windows."""
    with open(MODELS_DIR / "class_names.json", "r", encoding="utf-8") as f:
        class_names = json.load(f)

    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]
    in_scale, in_zero = in_det["quantization"]
    out_scale, out_zero = out_det["quantization"]

    audio = load_and_clean_audio(wav_path, target_sr=SAMPLE_RATE)
    windows = slice_audio_windows(audio, window_samples=WINDOW_SAMPLES, hop_samples=WINDOW_SAMPLES)

    all_probs = []
    total_ms = 0.0

    for idx, w in enumerate(windows):
        spec = audio_to_log_mel(w, sr=SAMPLE_RATE)
        inp = np.expand_dims(spec, axis=0)
        if in_det["dtype"] == np.int8:
            inp_q = np.clip(np.round(inp / in_scale + in_zero), -128, 127).astype(np.int8)
        else:
            inp_q = inp.astype(np.float32)

        t0 = time.perf_counter()
        interpreter.set_tensor(in_det["index"], inp_q)
        interpreter.invoke()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        total_ms += elapsed_ms

        raw_out = interpreter.get_tensor(out_det["index"])[0]
        if out_det["dtype"] == np.int8:
            probs = (raw_out.astype(np.float32) - out_zero) * out_scale
        else:
            probs = raw_out.astype(np.float32)

        all_probs.append(probs)
        if per_window:
            w_idx = int(np.argmax(probs))
            print(f"  Window {idx:02d} ({elapsed_ms:.2f} ms) -> {class_names[w_idx]} ({probs[w_idx] * 100:.1f}%)")

    avg_probs = np.mean(all_probs, axis=0)
    avg_probs = avg_probs / (np.sum(avg_probs) + 1e-8)

    pred_idx = int(np.argmax(avg_probs))
    pred_cls = class_names[pred_idx]
    conf = float(avg_probs[pred_idx])

    # Open-set / Unknown-insect detection via confidence & normalized Shannon entropy
    eps = 1e-8
    norm_entropy = float(-np.sum(avg_probs * np.log(avg_probs + eps)) / np.log(len(class_names)))
    is_unknown = (pred_cls != "background") and (conf < ALERT_CONFIDENCE_THRESHOLD or norm_entropy > 0.45)

    print(f"\nFile: {wav_path} ({len(windows)} window(s), {total_ms:.2f} ms total)")
    if is_unknown:
        print(
            f"Prediction: unknown_insect (Top match: {pred_cls} at {conf * 100:.2f}%, "
            f"Entropy: {norm_entropy:.2f}) [ALERT: UNKNOWN INSECT DETECTED]"
        )
    else:
        alert = " [ALERT: PEST DETECTED]" if (pred_cls != "background" and conf >= ALERT_CONFIDENCE_THRESHOLD) else ""
        print(f"Prediction: {pred_cls} ({conf * 100:.2f}% | Entropy: {norm_entropy:.2f}){alert}")

    for name, p in zip(class_names, avg_probs):
        print(f"  {name:<26}: {p * 100:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Laptop INT8 TFLite Pest Inference (File-Level)")
    parser.add_argument("wav_path", type=Path, help="Path to a .wav file to classify")
    parser.add_argument("--model", type=Path, default=MODELS_DIR / "pest_model_int8.tflite")
    parser.add_argument("--per-window", action="store_true", help="Also print per-window predictions")
    args = parser.parse_args()
    predict_wav(args.wav_path, args.model, per_window=args.per_window)
