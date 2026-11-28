"""Training script for Edge Acoustic Sensing CNN."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

from src.config import (
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    RAW_DATA_DIR,
    RESULTS_DIR,
)
from src.data.dataset_loader import (
    discover_dataset,
    generate_smoke_test_dataset,
    split_files_stratified,
)
from src.features.preprocess import build_feature_arrays
from src.model.cnn_model import build_edge_cnn


def plot_training_curves(history: tf.keras.callbacks.History, out_path: Path) -> None:
    """Save training & validation loss/accuracy curves."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(history.history["accuracy"], label="Train Acc")
    axes[0].plot(history.history["val_accuracy"], label="Val Acc")
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history.history["loss"], label="Train Loss")
    axes[1].plot(history.history["val_loss"], label="Val Loss")
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def train_pipeline(
    raw_dir: Path = RAW_DATA_DIR,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    augment_factor: int = 1,
    use_sample_data: bool = False,
) -> None:
    """Execute end-to-end data loading, feature extraction, CNN training, and artifact saving."""
    tf.keras.utils.set_random_seed(RANDOM_SEED)

    if use_sample_data:
        print("Generating offline smoke-test dataset...")
        generate_smoke_test_dataset(raw_dir=raw_dir)

    class_names, samples = discover_dataset(raw_dir)
    splits = split_files_stratified(samples)
    print(f"Discovered {len(samples)} files across {len(class_names)} classes: {class_names}")

    print("Extracting Log-Mel Spectrograms...")
    X_train, y_train = build_feature_arrays(splits["train"], is_train=True, augment_factor=augment_factor)
    X_val, y_val = build_feature_arrays(splits["val"], is_train=False, augment_factor=0)
    X_test, y_test = build_feature_arrays(splits["test"], is_train=False, augment_factor=0)

    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    # Persist processed splits for evaluation & INT8 representative calibration
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        PROCESSED_DATA_DIR / "splits.npz",
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODELS_DIR / "class_names.json", "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)

    # Handle class imbalance
    unique_classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=unique_classes, y=y_train)
    class_weight_dict = {int(c): float(w) for c, w in zip(unique_classes, weights)}

    model = build_edge_cnn(num_classes=len(class_names))
    model.summary()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    best_model_path = MODELS_DIR / "pest_cnn.keras"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(best_model_path),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-5,
            verbose=1,
        ),
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weight_dict,
        callbacks=callbacks,
        verbose=1,
    )

    plot_training_curves(history, RESULTS_DIR / "training_curves.png")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Saved best model to {best_model_path}")
    print(f"Held-out Test Accuracy: {test_acc:.4f} | Test Loss: {test_loss:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Edge Acoustic Sensing CNN")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--augment-factor", type=int, default=1)
    parser.add_argument("--sample-data", action="store_true", help="Generate smoke-test audio if data/raw is empty")
    args = parser.parse_args()

    train_pipeline(
        epochs=args.epochs,
        batch_size=args.batch_size,
        augment_factor=args.augment_factor,
        use_sample_data=args.sample_data,
    )
