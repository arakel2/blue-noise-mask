# Blue Noise Threshold Mask

Pre-generated blue noise threshold masks for FM screening / stochastic halftoning, plus a PyTorch/CUDA generator based on the Void-and-Cluster algorithm.

## Download

Ready-to-use masks are available in [Releases](../../releases):

| Size | Tiling period at 400 dpi | File |
|------|--------------------------|------|
| 1024 × 1024 | ~65 mm | `blue_noise_1024x1024.png` |
| 4096 × 4096 | ~260 mm | `blue_noise_4096x4096.png` |

All masks are 8-bit grayscale PNG (values 0–255). The mask files are released under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) – use them for any purpose without restriction.

## How to use the mask

Compare each pixel of your grayscale image against the corresponding pixel in the mask. If the image value is greater than the mask value, set a dot. Otherwise, leave it empty.

```python
import numpy as np
from PIL import Image

mask = np.array(Image.open("blue_noise_1024x1024.png"))
H, W = mask.shape

# Load a grayscale separation (e.g. one CMYK channel)
channel = np.array(Image.open("cyan_separation.tif"))

# Tile the mask to cover the full image
mask_tiled = np.tile(mask, (
    (channel.shape[0] + H - 1) // H,
    (channel.shape[1] + W - 1) // W
))[:channel.shape[0], :channel.shape[1]]

# Apply threshold to produce 1-bit output
output = (channel > mask_tiled).astype(np.uint8) * 255
Image.fromarray(output, mode='L').save("cyan_1bit.tif")
```

## Generate your own mask

Requires an NVIDIA GPU with CUDA support.

```bash
pip install -r requirements.txt
python generate.py 1024            # 1024x1024, sigma=1.5, seed=42
python generate.py 2048 2.0        # 2048x2048, sigma=2.0
python generate.py 1024 1.5 12345  # custom seed
```

### Generation times

Measured on an NVIDIA GeForce GTX 1070:

| Size | Approximate time |
|------|-----------------|
| 512 × 512 | ~2 min |
| 1024 × 1024 | ~12 min |
| 4096 × 4096 | ~8–9 h |

### Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `size` | 512 | Width and height of the square mask |
| `sigma` | 1.5 | Gaussian sigma for energy computation. Higher values produce smoother dot distributions. |
| `seed` | 42 | Random seed for reproducibility |

## How it works

The Void-and-Cluster algorithm assigns each pixel a priority rank that determines when it becomes active. The key idea:

1. Start with a random set of active pixels (10%).
2. **Refine:** repeatedly move the pixel in the densest cluster to the largest void until the pattern is evenly distributed.
3. **Rank downward:** remove cluster pixels one by one, assigning decreasing ranks. The most isolated pixel gets rank 0 (activates first when it gets dark).
4. **Rank upward:** fill void pixels one by one, assigning increasing ranks. The last pixel filled gets the highest rank (activates last).

The result is a threshold mask where, at every possible tone level, the set of active pixels exhibits blue noise properties: evenly
spaced with no visible patterns, clustering, or voids. 

"Density" is measured using a Gaussian-weighted energy function. After each pixel toggle, only the local neighborhood is updated
(incremental update), making the algorithm efficient. 

## Reference

Robert Ulichney, "The void-and-cluster method for dither array generation," *Proc. SPIE 1913, Human Vision, Visual Processing,
and Digital Display IV*, 1993.

## Acknowledgments

Code developed with assistance from Claude (Anthropic).

## License

Code: [MIT License](LICENSE)
Generated mask files: [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/)