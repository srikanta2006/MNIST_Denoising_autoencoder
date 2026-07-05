"""
data.py
--------
Loads MNIST and generates noisy versions of images using several
noise models (Gaussian, Salt & Pepper, Speckle). Having more than one
noise type makes the model's robustness meaningful to report, instead
of only handling one synthetic corruption.
"""

import numpy as np
import tensorflow as tf


def _load_full_mnist_via_keras():
    (x_train, _), (x_test, _) = tf.keras.datasets.mnist.load_data()
    return x_train, x_test


def _load_bundled_mnist_via_mlxtend():
    """
    Fallback for restricted-network environments: mlxtend ships a
    5,000-sample MNIST subset (500 per digit) as package data, so no
    external download is required beyond the normal `pip install`.
    Full-size MNIST (60k/10k) is used automatically instead whenever
    the standard Keras download succeeds (e.g. on Colab or a normal
    internet connection).
    """
    from mlxtend.data import mnist_data
    x, _ = mnist_data()  # (5000, 784), values in [0, 255]
    x = x.reshape(-1, 28, 28).astype("float32")
    split = int(0.8 * len(x))
    return x[:split], x[split:]


def load_mnist():
    """Load and normalize MNIST to [0, 1], shape (N, 28, 28, 1)."""
    try:
        x_train, x_test = _load_full_mnist_via_keras()
    except Exception as e:
        print(f"[data] Full MNIST download unavailable ({e}); "
              f"using bundled mlxtend subset instead.")
        x_train, x_test = _load_bundled_mnist_via_mlxtend()

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)
    return x_train, x_test


def add_gaussian_noise(images, factor=0.4, seed=None):
    rng = np.random.default_rng(seed)
    noisy = images + factor * rng.normal(loc=0.0, scale=1.0, size=images.shape)
    return np.clip(noisy, 0.0, 1.0).astype("float32")


def add_salt_pepper_noise(images, amount=0.05, seed=None):
    rng = np.random.default_rng(seed)
    noisy = images.copy()
    mask = rng.random(images.shape)
    noisy[mask < (amount / 2)] = 0.0
    noisy[mask > 1 - (amount / 2)] = 1.0
    return noisy.astype("float32")


def add_speckle_noise(images, factor=0.3, seed=None):
    rng = np.random.default_rng(seed)
    noisy = images + images * factor * rng.normal(loc=0.0, scale=1.0, size=images.shape)
    return np.clip(noisy, 0.0, 1.0).astype("float32")


NOISE_FUNCTIONS = {
    "gaussian": add_gaussian_noise,
    "salt_pepper": add_salt_pepper_noise,
    "speckle": add_speckle_noise,
}


def make_mixed_noise_dataset(images, seed=0):
    """
    Split the dataset into three equal chunks and apply a different
    noise type to each chunk, then recombine. This trains the model
    to be robust to more than a single corruption type, which is a
    more realistic denoising setting than the single-Gaussian-noise
    version of the classic tutorial.
    """
    n = len(images)
    chunk = n // 3
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)

    idx_gauss = idx[:chunk]
    idx_sp = idx[chunk:2 * chunk]
    idx_speckle = idx[2 * chunk:]

    noisy = np.empty_like(images)
    noisy[idx_gauss] = add_gaussian_noise(images[idx_gauss], seed=seed)
    noisy[idx_sp] = add_salt_pepper_noise(images[idx_sp], seed=seed + 1)
    noisy[idx_speckle] = add_speckle_noise(images[idx_speckle], seed=seed + 2)

    return noisy
