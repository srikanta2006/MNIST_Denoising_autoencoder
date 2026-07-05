"""
losses.py
---------
Plain per-pixel losses (MSE/BCE) don't penalize structural distortion.
This combined loss adds an SSIM term so the model is pushed towards
reconstructions that look structurally correct to a human, not just
pixel-close on average.
"""

import tensorflow as tf


def ssim_loss(y_true, y_pred):
    return 1.0 - tf.reduce_mean(tf.image.ssim(y_true, y_pred, max_val=1.0))


def combined_mse_ssim_loss(alpha=0.84):
    """
    alpha weights the SSIM term. alpha=0.84 follows common practice in
    image-restoration literature (e.g. Zhao et al., "Loss Functions for
    Image Restoration with Neural Networks") which found this blend to
    outperform either loss alone.
    """
    mse = tf.keras.losses.MeanSquaredError()

    def loss_fn(y_true, y_pred):
        return alpha * ssim_loss(y_true, y_pred) + (1 - alpha) * mse(y_true, y_pred)

    return loss_fn
