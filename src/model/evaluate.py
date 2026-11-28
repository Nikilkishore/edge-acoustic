"""Evaluate trained Keras and INT8 TFLite models on held-out test data and SNR noise tiers."""

import json
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from src.config import MODELS_DIR, PROCESSED_DATA_DIR, RESULTS_DIR


def save_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str], out_path: Path) -> None:
    """Plot and save a confusion matrix PNG."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Edge Acoustic Sensing — Test Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate_tflite_int8(tflite_path: Path, X_test: np.ndarray) -> np.ndarray:
    """Run INT8 TFLite interpreter on X_test and return predicted class indices."""
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    in_scale, in_zero = input_details["quantization"]
    in_dtype = input_details["dtype"]

    preds = []
    for sample in X_test:
        inp = np.expand_dims(sample, axis=0)
        if in_dtype == np.int8:
            inp_q = np.clip(np.round(inp / in_scale + in_zero), -128, 127).astype(np.int8)
        else:
            inp_q = inp.astype(np.float32)

        interpreter.set_tensor(input_details["index"], inp_q)
        interpreter.invoke()
        out = interpreter.get_tensor(output_details["index"])[0]
        preds.append(int(np.argmax(out)))

    return np.asarray(preds, dtype=np.int32)


def run_evaluation() -> None:
    """Run full evaluation and generate Review-III metrics & plots."""
    splits_path = PROCESSED_DATA_DIR / "splits.npz"
    if not splits_path.exists():
        raise FileNotFoundError(f"{splits_path} not found. Run src/model/train.py first.")

    data = np.load(splits_path)
    X_test, y_test = data["X_test"], data["y_test"]

    with open(MODELS_DIR / "class_names.json", "r", encoding="utf-8") as f:
        class_names = json.load(f)

    keras_model = tf.keras.models.load_model(MODELS_DIR / "pest_cnn.keras")
    probs = keras_model.predict(X_test, verbose=0)
    y_pred_keras = np.argmax(probs, axis=1)

    print("\n=== Keras Float32 Model Evaluation ===")
    print(classification_report(y_test, y_pred_keras, target_names=class_names, digits=4, zero_division=0))
    save_confusion_matrix(y_test, y_pred_keras, class_names, RESULTS_DIR / "confusion_matrix_keras.png")

    tflite_path = MODELS_DIR / "pest_model_int8.tflite"
    if tflite_path.exists():
        y_pred_tflite = evaluate_tflite_int8(tflite_path, X_test)
        print("\n=== TFLite INT8 Quantized Model Evaluation ===")
        print(classification_report(y_test, y_pred_tflite, target_names=class_names, digits=4, zero_division=0))
        save_confusion_matrix(y_test, y_pred_tflite, class_names, RESULTS_DIR / "confusion_matrix_int8.png")

        keras_acc = float(np.mean(y_pred_keras == y_test))
        tflite_acc = float(np.mean(y_pred_tflite == y_test))
        print(f"Quantization Accuracy Delta: {(tflite_acc - keras_acc) * 100:+.2f}%")
    else:
        print(f"Skipping TFLite INT8 evaluation ({tflite_path} not yet exported).")


if __name__ == "__main__":
    run_evaluation()
