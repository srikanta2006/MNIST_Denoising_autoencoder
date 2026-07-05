# MNIST Image Denoising Autoencoder

Deep learning project that removes noise from handwritten digit images using
convolutional autoencoders, trained and evaluated on MNIST.

This goes beyond the standard single-Gaussian-noise tutorial version in three
ways:

1. **Multi-noise training** — the model is trained on a mix of Gaussian,
   salt-and-pepper, and speckle noise instead of just one corruption type, so
   it generalizes to more realistic degradations.
2. **U-Net + self-attention architecture** — skip connections preserve fine
   stroke detail that a plain bottleneck autoencoder blurs out, and a
   lightweight self-attention block at the bottleneck lets the network focus
   on the spatial regions that matter most for reconstruction.
3. **Ablation comparison** — a plain Conv2D baseline autoencoder is trained
   under identical conditions, so the improvement from the architectural
   changes is measured, not just asserted.

## Results

| Model | PSNR (dB) ↑ | SSIM ↑ |
|---|---|---|
| Noisy input (no denoising) | 16.55 | 0.708 |
| Baseline Conv2D autoencoder | 19.78 | 0.887 |
| **U-Net + Attention autoencoder** | **23.78** | **0.942** |

*(Numbers from `outputs/metrics_comparison.png`; regenerate with `src/evaluate.py`.)*

![Comparison grid](outputs/comparison_grid.png)
![Metrics comparison](outputs/metrics_comparison.png)

## Architecture

**Baseline autoencoder** — Conv2D + MaxPooling encoder → Conv2D + UpSampling
decoder, no skip connections. Included as the ablation reference.

**U-Net + Attention autoencoder** (main model):
```
Input (28x28x1)
  ├─ Conv2D(32) ───────────────────────────────┐ skip
  │     └─ MaxPool → Conv2D(64) ──────┐ skip    │
  │            └─ MaxPool → Conv2D(64) → SelfAttention2D (bottleneck)
  │                                    │
  │            ┌─ UpSample → Concat ◄──┘
  │     ┌─ Conv2D(64) → UpSample → Concat ◄──────┘
  └─ Conv2D(32) → Conv2D(1, sigmoid) → Output (28x28x1)
```

Loss function: a weighted combination of MSE and (1 − SSIM), which pushes the
model towards structurally accurate reconstructions rather than only
minimizing average pixel error (`src/losses.py`).

## Repo structure

```
mnist-denoising-autoencoder/
├── src/
│   ├── data.py       # MNIST loading + Gaussian/salt-pepper/speckle noise generation
│   ├── model.py       # baseline and U-Net+attention architectures
│   ├── losses.py       # combined MSE + SSIM loss
│   ├── train.py        # training entrypoint (trains and saves both models)
│   └── evaluate.py     # PSNR/SSIM benchmarking + visualization
├── saved_models/        # trained model weights (.keras format)
├── outputs/              # generated comparison grid + metrics chart
├── notebooks/
│   └── demo.ipynb        # quick interactive demo notebook
├── requirements.txt
└── README.md
```

## Usage

```bash
pip install -r requirements.txt

# Train both models (baseline + U-Net attention)
python src/train.py --epochs 15

# Train only one
python src/train.py --epochs 15 --only unet

# Evaluate saved models: prints PSNR/SSIM, saves comparison images to outputs/
python src/evaluate.py
```

Loading a saved model for inference:

```python
import tensorflow as tf
from src.model import SelfAttention2D  # registers the custom layer

model = tf.keras.models.load_model(
    "saved_models/unet_attention_autoencoder.keras"
)
denoised = model.predict(noisy_images)  # noisy_images: (N, 28, 28, 1), float32 in [0,1]
```

## Notes on the dataset

`src/data.py` loads full MNIST (60k train / 10k test) via
`tf.keras.datasets.mnist.load_data()` when internet access to Google's
dataset mirror is available (e.g. Colab, a normal machine). If that download
is blocked by a restrictive network/firewall, it automatically falls back to
a bundled 5,000-image MNIST subset shipped inside the `mlxtend` package, so
the pipeline still runs end-to-end with zero manual downloads either way.
The trained models included in `saved_models/` in this repo were trained on
the fallback subset; retraining with `python src/train.py` on a machine with
normal internet access will pick up the full 60k-image training set
automatically and should improve results further.

## Possible extensions

- Try additional noise types (motion blur, JPEG compression artifacts).
- Compare against a denoising diffusion model as a stronger (heavier) baseline.
- Extend to a real-world scanned-document dataset for a practical, India-specific
  use case (e.g. restoring noisy scanned handwritten forms/records).
