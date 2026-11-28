"""Convert Keras model to Full-Integer INT8 TFLite and export C headers for ESP32."""

import argparse
import json
from pathlib import Path
from typing import Tuple

import numpy as np
import tensorflow as tf

from src.config import FIRMWARE_DIR, MODELS_DIR, PROCESSED_DATA_DIR


def convert_to_int8_tflite(
    keras_path: Path = MODELS_DIR / "pest_cnn.keras",
    splits_path: Path = PROCESSED_DATA_DIR / "splits.npz",
    out_tflite_path: Path = MODELS_DIR / "pest_model_int8.tflite",
) -> Tuple[Path, dict]:
    """Perform Full Integer (INT8) Post-Training Quantization."""
    model = tf.keras.models.load_model(keras_path)
    data = np.load(splits_path)
    X_cal = data["X_train"]

    def representative_dataset():
        step = max(1, len(X_cal) // 100)
        for sample in X_cal[::step][:100]:
            yield [np.expand_dims(sample, axis=0).astype(np.float32)]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    tflite_bytes = converter.convert()
    out_tflite_path.parent.mkdir(parents=True, exist_ok=True)
    out_tflite_path.write_bytes(tflite_bytes)

    interpreter = tf.lite.Interpreter(model_content=tflite_bytes)
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]

    meta = {
        "tflite_size_bytes": len(tflite_bytes),
        "input_shape": [int(d) for d in in_det["shape"]],
        "input_dtype": str(in_det["dtype"]),
        "input_scale": float(in_det["quantization"][0]),
        "input_zero_point": int(in_det["quantization"][1]),
        "output_shape": [int(d) for d in out_det["shape"]],
        "output_dtype": str(out_det["dtype"]),
        "output_scale": float(out_det["quantization"][0]),
        "output_zero_point": int(out_det["quantization"][1]),
    }
    return out_tflite_path, meta


def write_c_model_header(tflite_path: Path, header_path: Path, symbol_name: str = "pest_cnn_model") -> None:
    """Write a TFLite flatbuffer binary as an aligned C byte array header (no xxd required)."""
    raw = tflite_path.read_bytes()
    header_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "#ifndef PEST_MODEL_H",
        "#define PEST_MODEL_H",
        "",
        "#include <cstdint>",
        "",
        f"alignas(8) const unsigned char {symbol_name}[] = {{",
    ]
    for i in range(0, len(raw), 12):
        chunk = ", ".join(f"0x{b:02x}" for b in raw[i : i + 12])
        lines.append(f"  {chunk},")
    lines.extend([
        "};",
        f"const unsigned int {symbol_name}_len = {len(raw)};",
        "",
        "#endif  // PEST_MODEL_H",
        "",
    ])
    header_path.write_text("\n".join(lines), encoding="utf-8")


def write_test_vectors_header(
    splits_path: Path,
    class_names_path: Path,
    meta: dict,
    out_path: Path,
) -> None:
    """Export one real INT8-quantized test spectrogram per class for Wokwi/ESP32 verification."""
    data = np.load(splits_path)
    X_test, y_test = data["X_test"], data["y_test"]
    with open(class_names_path, "r", encoding="utf-8") as f:
        class_names = json.load(f)

    in_scale = meta["input_scale"]
    in_zero = meta["input_zero_point"]

    samples_c = []
    labels_c = []
    for cls_idx, cls_name in enumerate(class_names):
        matches = np.where(y_test == cls_idx)[0]
        if len(matches) == 0:
            continue
        spec = X_test[matches[0]].flatten()
        q_spec = np.clip(np.round(spec / in_scale + in_zero), -128, 127).astype(np.int8)
        vals = ", ".join(str(int(v)) for v in q_spec)
        samples_c.append(f"  {{ {vals} }}  // {cls_name}")
        labels_c.append(f'  "{cls_name}"')

    num_vecs = len(samples_c)
    vec_len = int(np.prod(meta["input_shape"]))
    lines = [
        "#ifndef TEST_VECTORS_H",
        "#define TEST_VECTORS_H",
        "",
        "#include <cstdint>",
        "",
        f"constexpr int kNumClasses = {len(class_names)};",
        f"constexpr int kNumTestVectors = {num_vecs};",
        f"constexpr int kInputElements = {vec_len};",
        f"constexpr float kOutputScale = {meta['output_scale']:.8f}f;",
        f"constexpr int kOutputZeroPoint = {meta['output_zero_point']};",
        "",
        "const char* kClassNames[kNumClasses] = {",
        ",\n".join(f'  "{name}"' for name in class_names),
        "};",
        "",
        "const int8_t kTestSpectrograms[kNumTestVectors][kInputElements] = {",
        ",\n".join(samples_c),
        "};",
        "",
        "const char* kTestExpectedLabels[kNumTestVectors] = {",
        ",\n".join(labels_c),
        "};",
        "",
        "#endif  // TEST_VECTORS_H",
        "",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export INT8 TFLite model & ESP32 C headers")
    parser.add_argument("--verify", action="store_true", help="Print model quantization metadata")
    args = parser.parse_args()

    tflite_path, meta = convert_to_int8_tflite()
    write_c_model_header(tflite_path, FIRMWARE_DIR / "model.h")
    write_test_vectors_header(
        PROCESSED_DATA_DIR / "splits.npz",
        MODELS_DIR / "class_names.json",
        meta,
        FIRMWARE_DIR / "test_vectors.h",
    )

    print(f"Exported INT8 TFLite: {tflite_path} ({meta['tflite_size_bytes'] / 1024:.2f} KB)")
    print(f"Exported C header:    {FIRMWARE_DIR / 'model.h'}")
    print(f"Exported test vecs:   {FIRMWARE_DIR / 'test_vectors.h'}")
    if args.verify:
        print("Quantization Metadata:", json.dumps(meta, indent=2))
