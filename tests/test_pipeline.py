"""Unit tests for Edge Acoustic Sensing preprocessing, splitting, model, and INT8 export."""

from pathlib import Path
import numpy as np
import pytest

from src.config import SPEC_SHAPE, WINDOW_SAMPLES
from src.data.dataset_loader import (
    discover_dataset,
    generate_smoke_test_dataset,
    split_files_stratified,
)
from src.export.export_tflite import convert_to_int8_tflite, write_c_model_header
from src.features.preprocess import audio_to_log_mel, slice_audio_windows
from src.model.cnn_model import build_edge_cnn


def test_spectrogram_shape_and_range():
    t = np.linspace(0, 1.0, WINDOW_SAMPLES, endpoint=False)
    sig = (0.2 * np.sin(2 * np.pi * 1500 * t)).astype(np.float32)
    spec = audio_to_log_mel(sig)
    assert spec.shape == SPEC_SHAPE
    assert spec.dtype == np.float32
    assert 0.0 <= float(spec.min()) <= float(spec.max()) <= 1.0


def test_slice_pads_short_audio():
    short = np.ones(4000, dtype=np.float32)
    windows = slice_audio_windows(short)
    assert len(windows) == 1
    assert len(windows[0]) == WINDOW_SAMPLES


def test_file_split_has_zero_leakage(tmp_path: Path):
    generate_smoke_test_dataset(raw_dir=tmp_path, files_per_class=10, duration_sec=1.5)
    classes, samples = discover_dataset(tmp_path)
    assert len(classes) == 4
    splits = split_files_stratified(samples)

    train_paths = {p for p, _ in splits["train"]}
    val_paths = {p for p, _ in splits["val"]}
    test_paths = {p for p, _ in splits["test"]}

    assert train_paths.isdisjoint(val_paths)
    assert train_paths.isdisjoint(test_paths)
    assert val_paths.isdisjoint(test_paths)


def test_edge_cnn_parameter_budget():
    model = build_edge_cnn(num_classes=4)
    assert model.count_params() < 25000
    dummy = np.zeros((2, *SPEC_SHAPE), dtype=np.float32)
    out = model(dummy, training=False)
    assert out.shape == (2, 4)


def test_int8_tflite_export_and_header(tmp_path: Path):
    model = build_edge_cnn(num_classes=4)
    keras_path = tmp_path / "test.keras"
    model.save(keras_path)

    splits_path = tmp_path / "splits.npz"
    X = np.random.rand(12, *SPEC_SHAPE).astype(np.float32)
    y = np.array([0, 1, 2, 3] * 3, dtype=np.int32)
    np.savez(splits_path, X_train=X, y_train=y, X_test=X, y_test=y)

    tflite_path, meta = convert_to_int8_tflite(
        keras_path=keras_path,
        splits_path=splits_path,
        out_tflite_path=tmp_path / "test_int8.tflite",
    )
    assert tflite_path.exists()
    assert meta["tflite_size_bytes"] < 100 * 1024

    header_path = tmp_path / "model.h"
    write_c_model_header(tflite_path, header_path)
    header_text = header_path.read_text(encoding="utf-8")
    assert "pest_cnn_model[]" in header_text
    assert "alignas(8)" in header_text
