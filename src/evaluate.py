"""
evaluate.py
-----------
Loads saved models, benchmarks PSNR/SSIM against the noisy baseline,
saves a side-by-side visual comparison grid and a metrics bar chart
to outputs/.

Usage:
    python src/evaluate.py
"""

import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

sys.path.append(os.path.dirname(__file__))

from data import load_mnist, make_mixed_noise_dataset
from model import SelfAttention2D  # noqa: F401 (registers custom layer for deserialization)

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "saved_models")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")


def compute_metrics(originals, reconstructed):
    psnr_scores, ssim_scores = [], []
    for o, r in zip(originals, reconstructed):
        o, r = o.squeeze(), r.squeeze()
        psnr_scores.append(psnr(o, r, data_range=1.0))
        ssim_scores.append(ssim(o, r, data_range=1.0))
    return float(np.mean(psnr_scores)), float(np.mean(ssim_scores))


def save_comparison_grid(x_test, x_test_noisy, reconstructions_by_model, n=8):
    n_rows = 2 + len(reconstructions_by_model)
    plt.figure(figsize=(2 * n, 2 * n_rows))

    for i in range(n):
        ax = plt.subplot(n_rows, n, i + 1)
        plt.imshow(x_test[i].squeeze(), cmap="gray")
        if i == 0:
            ax.set_ylabel("Original", fontsize=12)
        plt.xticks([]); plt.yticks([])

        ax = plt.subplot(n_rows, n, n + i + 1)
        plt.imshow(x_test_noisy[i].squeeze(), cmap="gray")
        if i == 0:
            ax.set_ylabel("Noisy", fontsize=12)
        plt.xticks([]); plt.yticks([])

        for row_idx, (name, recon) in enumerate(reconstructions_by_model.items()):
            ax = plt.subplot(n_rows, n, (2 + row_idx) * n + i + 1)
            plt.imshow(recon[i].squeeze(), cmap="gray")
            if i == 0:
                ax.set_ylabel(name, fontsize=12)
            plt.xticks([]); plt.yticks([])

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "comparison_grid.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved visual comparison to {path}")


def save_metrics_chart(metrics):
    labels = list(metrics.keys())
    psnr_vals = [metrics[k][0] for k in labels]
    ssim_vals = [metrics[k][1] for k in labels]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(labels, psnr_vals, color="#4C72B0")
    axes[0].set_title("PSNR (dB) — higher is better")
    axes[0].tick_params(axis="x", rotation=20)

    axes[1].bar(labels, ssim_vals, color="#55A868")
    axes[1].set_title("SSIM — higher is better")
    axes[1].tick_params(axis="x", rotation=20)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "metrics_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved metrics chart to {path}")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading MNIST test set and generating mixed noise...")
    _, x_test = load_mnist()
    x_test_noisy = make_mixed_noise_dataset(x_test, seed=100)

    metrics = {}
    reconstructions_by_model = {}

    baseline_path = os.path.join(MODEL_DIR, "baseline_autoencoder.keras")
    unet_path = os.path.join(MODEL_DIR, "unet_attention_autoencoder.keras")

    metrics["Noisy input"] = compute_metrics(x_test, x_test_noisy)

    if os.path.exists(baseline_path):
        baseline = tf.keras.models.load_model(baseline_path, compile=False)
        recon = baseline.predict(x_test_noisy, verbose=0)
        reconstructions_by_model["Baseline AE"] = recon
        metrics["Baseline AE"] = compute_metrics(x_test, recon)

    if os.path.exists(unet_path):
        unet = tf.keras.models.load_model(unet_path, compile=False)
        recon = unet.predict(x_test_noisy, verbose=0)
        reconstructions_by_model["U-Net+Attn AE"] = recon
        metrics["U-Net+Attn AE"] = compute_metrics(x_test, recon)

    print("\n--- Metrics (PSNR dB, SSIM) ---")
    for name, (p, s) in metrics.items():
        print(f"{name:15s}  PSNR: {p:6.2f} dB   SSIM: {s:.4f}")

    if reconstructions_by_model:
        save_comparison_grid(x_test, x_test_noisy, reconstructions_by_model)
        save_metrics_chart(metrics)


if __name__ == "__main__":
    main()
