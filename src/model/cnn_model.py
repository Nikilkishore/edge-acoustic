"""Compact, ESP32-friendly 2D Depthwise-Separable CNN for acoustic pest classification."""

import tensorflow as tf
from tensorflow.keras import layers, models

from src.config import SPEC_SHAPE


def build_edge_cnn(num_classes: int, input_shape: tuple = SPEC_SHAPE) -> tf.keras.Model:
    """Build a lightweight CNN (< 25K params) that fits comfortably in ESP32 SRAM."""
    inputs = layers.Input(shape=input_shape, name="mel_spectrogram")

    # Block 1: Standard Conv2D to capture low-level spectral edges
    x = layers.Conv2D(16, (3, 3), padding="same", use_bias=False, name="conv1")(inputs)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.ReLU(name="relu1")(x)
    x = layers.MaxPooling2D((2, 2), name="pool1")(x)

    # Block 2: Depthwise-Separable Conv2D for parameter & MAC efficiency
    x = layers.DepthwiseConv2D((3, 3), padding="same", use_bias=False, name="dwconv2")(x)
    x = layers.BatchNormalization(name="bn2_dw")(x)
    x = layers.ReLU(name="relu2_dw")(x)
    x = layers.Conv2D(32, (1, 1), padding="same", use_bias=False, name="pwconv2")(x)
    x = layers.BatchNormalization(name="bn2_pw")(x)
    x = layers.ReLU(name="relu2_pw")(x)
    x = layers.MaxPooling2D((2, 2), name="pool2")(x)

    # Block 3: Second Depthwise-Separable block
    x = layers.DepthwiseConv2D((3, 3), padding="same", use_bias=False, name="dwconv3")(x)
    x = layers.BatchNormalization(name="bn3_dw")(x)
    x = layers.ReLU(name="relu3_dw")(x)
    x = layers.Conv2D(48, (1, 1), padding="same", use_bias=False, name="pwconv3")(x)
    x = layers.BatchNormalization(name="bn3_pw")(x)
    x = layers.ReLU(name="relu3_pw")(x)

    # GlobalAveragePooling2D avoids huge Flatten() -> Dense() weight matrices
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.25, name="dropout")(x)
    x = layers.Dense(32, activation="relu", name="dense1")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="probs")(x)

    return models.Model(inputs=inputs, outputs=outputs, name="edge_pest_cnn")
