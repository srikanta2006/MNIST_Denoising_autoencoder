"""
train.py
--------
Trains the baseline autoencoder and the U-Net + attention autoencoder
on mixed-noise MNIST, then saves both models to saved_models/.

Usage:
    python src/train.py --epochs 15
"""

import argparse
import os
import sys

import tensorflow as tf

sys.path.append(os.path.dirname(__file__))

from data import load_mnist, make_mixed_noise_dataset
from model import build_baseline_autoencoder, build_unet_autoencoder
from losses import combined_mse_ssim_loss

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "saved_models")


def train_model(model, x_train_noisy, x_train, x_test_noisy, x_test, epochs, name):
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=combined_mse_ssim_loss())
    history = model.fit(
        x_train_noisy, x_train,
        validation_data=(x_test_noisy, x_test),
        epochs=epochs,
        batch_size=128,
        shuffle=True,
        verbose=2,
    )
    os.makedirs(MODEL_DIR, exist_ok=True)
    save_path = os.path.join(MODEL_DIR, f"{name}.keras")
    model.save(save_path)
    print(f"Saved model to {save_path}")
    return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--only", choices=["baseline", "unet", "both"], default="both")
    args = parser.parse_args()

    print("Loading MNIST...")
    x_train, x_test = load_mnist()

    print("Generating mixed-noise training/test sets (Gaussian + Salt&Pepper + Speckle)...")
    x_train_noisy = make_mixed_noise_dataset(x_train, seed=0)
    x_test_noisy = make_mixed_noise_dataset(x_test, seed=100)

    if args.only in ("baseline", "both"):
        print("\n=== Training baseline autoencoder ===")
        baseline = build_baseline_autoencoder()
        baseline.summary()
        train_model(baseline, x_train_noisy, x_train, x_test_noisy, x_test,
                    args.epochs, "baseline_autoencoder")

    if args.only in ("unet", "both"):
        print("\n=== Training U-Net + attention autoencoder ===")
        unet = build_unet_autoencoder()
        unet.summary()
        train_model(unet, x_train_noisy, x_train, x_test_noisy, x_test,
                    args.epochs, "unet_attention_autoencoder")


if __name__ == "__main__":
    main()
