"""
model.py
--------
Two architectures are provided:

1. build_baseline_autoencoder  - plain Conv2D encoder/decoder (no skip
   connections). Included as a reference/ablation baseline.

2. build_unet_autoencoder      - U-Net style encoder/decoder with skip
   connections plus a lightweight self-attention block at the
   bottleneck. This is the primary model used for the final deliverable
   because skip connections preserve fine stroke detail that a plain
   bottleneck architecture blurs out, and the attention block lets the
   network weigh which spatial regions matter most for reconstruction.
"""

import tensorflow as tf
import keras
from tensorflow.keras import layers, models


def build_baseline_autoencoder():
    inp = layers.Input(shape=(28, 28, 1))
    x = layers.Conv2D(32, 3, activation="relu", padding="same")(inp)
    x = layers.MaxPooling2D(2, padding="same")(x)
    x = layers.Conv2D(32, 3, activation="relu", padding="same")(x)
    encoded = layers.MaxPooling2D(2, padding="same")(x)

    x = layers.Conv2D(32, 3, activation="relu", padding="same")(encoded)
    x = layers.UpSampling2D(2)(x)
    x = layers.Conv2D(32, 3, activation="relu", padding="same")(x)
    x = layers.UpSampling2D(2)(x)
    out = layers.Conv2D(1, 3, activation="sigmoid", padding="same")(x)

    return models.Model(inp, out, name="baseline_autoencoder")


@keras.saving.register_keras_serializable(package="mnist_denoising")
class SelfAttention2D(layers.Layer):
    """Lightweight spatial self-attention block for a small feature map.

    Implemented as a proper Keras Layer (rather than raw tf.* ops on
    functional-API tensors) so it works cleanly with Keras 3's
    Functional model tracing.
    """

    def __init__(self, channels, **kwargs):
        super().__init__(**kwargs)
        self.channels = channels
        self.q_conv = layers.Conv2D(channels // 4, 1)
        self.k_conv = layers.Conv2D(channels // 4, 1)
        self.v_conv = layers.Conv2D(channels, 1)
        self.out_conv = layers.Conv2D(channels, 1)
        self.add = layers.Add()

    def call(self, x):
        h, w = x.shape[1], x.shape[2]
        q = self.q_conv(x)
        k = self.k_conv(x)
        v = self.v_conv(x)

        q_flat = tf.reshape(q, (-1, h * w, self.channels // 4))
        k_flat = tf.reshape(k, (-1, h * w, self.channels // 4))
        v_flat = tf.reshape(v, (-1, h * w, self.channels))

        attn = tf.matmul(q_flat, k_flat, transpose_b=True)
        attn = tf.nn.softmax(attn, axis=-1)
        out = tf.matmul(attn, v_flat)
        out = tf.reshape(out, (-1, h, w, self.channels))

        out = self.out_conv(out)
        return self.add([x, out])  # residual connection

    def get_config(self):
        config = super().get_config()
        config.update({"channels": self.channels})
        return config


def _self_attention_block(x, channels):
    return SelfAttention2D(channels)(x)


def build_unet_autoencoder():
    inp = layers.Input(shape=(28, 28, 1))

    # ---- Encoder ----
    e1 = layers.Conv2D(32, 3, activation="relu", padding="same")(inp)     # 28x28x32
    p1 = layers.MaxPooling2D(2, padding="same")(e1)                       # 14x14x32

    e2 = layers.Conv2D(64, 3, activation="relu", padding="same")(p1)      # 14x14x64
    p2 = layers.MaxPooling2D(2, padding="same")(e2)                       # 7x7x64

    # ---- Bottleneck + self-attention ----
    b = layers.Conv2D(64, 3, activation="relu", padding="same")(p2)       # 7x7x64
    b = _self_attention_block(b, 64)

    # ---- Decoder with skip connections ----
    u2 = layers.UpSampling2D(2)(b)                                        # 14x14x64
    u2 = layers.Concatenate()([u2, e2])                                   # skip connection
    d2 = layers.Conv2D(64, 3, activation="relu", padding="same")(u2)

    u1 = layers.UpSampling2D(2)(d2)                                       # 28x28x64
    u1 = layers.Concatenate()([u1, e1])                                   # skip connection
    d1 = layers.Conv2D(32, 3, activation="relu", padding="same")(u1)

    out = layers.Conv2D(1, 3, activation="sigmoid", padding="same")(d1)

    return models.Model(inp, out, name="unet_attention_autoencoder")
