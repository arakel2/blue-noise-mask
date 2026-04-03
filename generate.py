#!/usr/bin/env python3
"""
Blue Noise Threshold Mask Generator
Void-and-Cluster algorithm with GPU acceleration (PyTorch/CUDA).

Generates blue noise threshold masks for FM screening / stochastic
halftoning. The masks can be used to convert continuous-tone images
to binary (1-bit) output for printing.

Usage:
    python generate.py [size] [sigma] [seed]
    python generate.py 1024
    python generate.py 2048 2.0
    python generate.py 1024 1.5 12345

Author: Arakel2
License: MIT
Code developed with assistance from Claude (Anthropic).

Reference:
    Robert Ulichney, "The void-and-cluster method for dither array
    generation," Proc. SPIE 1913, Human Vision, Visual Processing,
    and Digital Display IV, 1993.
"""

import torch
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image
import time
import sys


def generate_blue_noise(size=512, sigma=1.5, seed=42):
    """
    Generate a blue noise threshold mask using the Void-and-Cluster
    algorithm.

    The algorithm assigns each pixel a rank (0..N-1) that determines
    when it becomes active. At every possible tone level, the set of
    active pixels exhibits blue noise properties: evenly spaced, no
    visible patterns, no clustering.

    Args:
        size:  Width and height of the square mask.
        sigma: Gaussian sigma for energy computation. Controls how
               far each pixel's influence reaches. Higher values
               produce smoother dot distributions.
        seed:  Random seed for reproducibility.

    Returns:
        numpy array (size x size), dtype int32, values 0..N-1.
    """
    rng = np.random.default_rng(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    H = W = size
    N = H * W

    # --- Gaussian kernel for incremental energy updates ---
    # The kernel defines how strongly nearby pixels influence each
    # other's energy. It wraps around (toroidal topology) so the
    # mask tiles seamlessly.
    radius = min(int(4 * sigma) + 1, size // 2)
    ax = np.arange(-radius, radius + 1, dtype=np.float32)
    ky, kx = np.meshgrid(ax, ax, indexing='ij')
    kernel_np = np.exp(-(kx ** 2 + ky ** 2) / (2.0 * sigma ** 2))
    kernel_np /= kernel_np.sum()
    kernel = torch.from_numpy(kernel_np).to(device)

    # Offset arrays for wrap-around indexing
    off_y = torch.arange(-radius, radius + 1, device=device)
    off_x = torch.arange(-radius, radius + 1, device=device)

    NEG_INF = float('-inf')
    POS_INF = float('inf')

    def find_tightest_cluster(energy, pattern):
        """Find the active pixel (1) with the highest energy."""
        masked = torch.where(pattern, energy, NEG_INF)
        idx = torch.argmax(masked).item()
        return divmod(idx, W)

    def find_largest_void(energy, pattern):
        """Find the inactive pixel (0) with the lowest energy."""
        masked = torch.where(~pattern, energy, POS_INF)
        idx = torch.argmin(masked).item()
        return divmod(idx, W)

    def update_energy(energy, y, x, sign):
        """
        Incrementally update the energy map after toggling a pixel.
        Instead of recomputing the full Gaussian convolution, we
        only add or subtract the kernel around the changed pixel.
        """
        ys = (off_y + y) % H
        xs = (off_x + x) % W
        energy[ys.unsqueeze(1), xs.unsqueeze(0)] += sign * kernel

    def report(done, total, t0, step_pct=5):
        """Print progress at regular intervals."""
        pct = done * 100 // total
        if done == 0 or pct != (done - 1) * 100 // total:
            if pct % step_pct == 0:
                elapsed = time.time() - t0
                rate = done / elapsed if elapsed > 0 else 0
                eta = (total - done) / rate if rate > 0 else 0
                print(f"  {pct:3d}%  ({done:,}/{total:,})  "
                      f"{elapsed:.0f}s  ETA {eta / 60:.1f} min")

    # --- Initial binary pattern: 10% of pixels randomly set ---
    frac = 0.1
    M = max(1, int(N * frac))
    indices = rng.choice(N, M, replace=False)
    pattern_np = np.zeros((H, W), dtype=np.bool_)
    for idx in indices:
        pattern_np[idx // W, idx % W] = True

    # Compute initial energy map using scipy (fast, exact),
    # then transfer to GPU
    energy_np = gaussian_filter(
        pattern_np.astype(np.float32), sigma=sigma, mode='wrap'
    )
    pattern = torch.from_numpy(pattern_np).to(device)
    energy = torch.from_numpy(energy_np).to(device)

    rank_matrix = torch.zeros((H, W), dtype=torch.int32, device=device)

    # === Phase 1: Refine initial pattern ===
    # Repeatedly move the pixel in the tightest cluster to the
    # largest void until no improvement is possible.
    print(f"Phase 1: Refining initial pattern ({M:,} pixels)...")
    t0 = time.time()

    for i in range(M * 2):
        cy, cx = find_tightest_cluster(energy, pattern)
        pattern[cy, cx] = False
        update_energy(energy, cy, cx, -1.0)

        vy, vx = find_largest_void(energy, pattern)

        if vy == cy and vx == cx:
            pattern[cy, cx] = True
            update_energy(energy, cy, cx, 1.0)
            print(f"  Converged after {i + 1} swaps "
                  f"({time.time() - t0:.1f}s)\n")
            break

        pattern[vy, vx] = True
        update_energy(energy, vy, vx, 1.0)

    # Save state for phase 3
    initial_pattern = pattern.clone()
    initial_energy = energy.clone()
    ones_count = int(pattern.sum().item())

    # === Phase 2: Remove clusters, assign ranks downward ===
    # Repeatedly remove the tightest cluster pixel and assign
    # decreasing ranks. The last pixel removed gets rank 0
    # (it was the most isolated, so it should activate first).
    print(f"Phase 2: Removing clusters ({ones_count:,} pixels)...")
    t0 = time.time()

    for rank in range(ones_count - 1, -1, -1):
        y, x = find_tightest_cluster(energy, pattern)
        rank_matrix[y, x] = rank
        pattern[y, x] = False
        update_energy(energy, y, x, -1.0)
        report(ones_count - 1 - rank, ones_count, t0)

    print(f"  Done ({time.time() - t0:.1f}s)\n")

    # === Phase 3: Fill voids, assign ranks upward ===
    # Repeatedly fill the largest void and assign increasing
    # ranks. The last pixel filled gets rank N-1 (it was in the
    # densest area, so it should activate last).
    remaining = N - ones_count
    print(f"Phase 3: Filling voids ({remaining:,} pixels)...")
    pattern.copy_(initial_pattern)
    energy.copy_(initial_energy)
    t0 = time.time()

    for rank in range(ones_count, N):
        y, x = find_largest_void(energy, pattern)
        rank_matrix[y, x] = rank
        pattern[y, x] = True
        update_energy(energy, y, x, 1.0)
        report(rank - ones_count, remaining, t0)

    print(f"  Done ({time.time() - t0:.1f}s)\n")

    return rank_matrix.cpu().numpy()


def ranks_to_uint8(ranks):
    """Convert rank matrix (0..N-1) to 8-bit threshold values (0..255)."""
    return (ranks.astype(np.float64) / ranks.size * 256) \
        .clip(0, 255).astype(np.uint8)


if __name__ == "__main__":
    size = int(sys.argv[1]) if len(sys.argv) > 1 else 512
    sigma = float(sys.argv[2]) if len(sys.argv) > 2 else 1.5
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 42

    print(f"{'=' * 55}")
    print(f"Blue Noise Mask  {size}x{size}  sigma={sigma}  seed={seed}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("WARNING: No CUDA GPU found, running on CPU.")
    print(f"{'=' * 55}\n")

    t_start = time.time()
    ranks = generate_blue_noise(size=size, sigma=sigma, seed=seed)
    total = time.time() - t_start
    print(f"Total time: {total:.1f}s ({total / 60:.1f} min)")

    mask = ranks_to_uint8(ranks)
    filename = f"blue_noise_{size}x{size}.png"
    Image.fromarray(mask, mode='L').save(filename)
    print(f"Saved: {filename}")
