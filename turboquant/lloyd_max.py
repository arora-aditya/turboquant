"""
Lloyd-Max codebook solver for the Beta distribution.
Computed once in NumPy at startup, then used as MLX constants.
"""

import numpy as np
import mlx.core as mx


def beta_pdf(x: np.ndarray, dim: int) -> np.ndarray:
    """f(x) ∝ (1 - x²)^((d-3)/2), the marginal distribution after WHT rotation."""
    exponent = (dim - 3) / 2
    val = 1.0 - x * x
    return np.where(val > 0, val ** exponent, 0.0)


def _conditional_mean(a: float, b: float, dim: int, steps: int = 1000) -> float:
    dx = (b - a) / steps
    xs = a + (np.arange(steps) + 0.5) * dx
    fx = beta_pdf(xs, dim)
    num = np.sum(xs * fx * dx)
    den = np.sum(fx * dx)
    return float(num / den) if den > 1e-30 else 0.0


def solve_lloyd_max(bits: int, dim: int, iters: int = 500) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (centroids, boundaries) as numpy arrays.
    centroids:  shape [2^bits]
    boundaries: shape [2^bits + 1]
    """
    k = 1 << bits
    # uniform initialization
    centroids = np.array([-1.0 + (2.0 * (i + 0.5)) / k for i in range(k)], dtype=np.float64)
    boundaries = np.zeros(k + 1, dtype=np.float64)

    for _ in range(iters):
        boundaries[0] = -1.0
        boundaries[k] = 1.0
        for i in range(1, k):
            boundaries[i] = (centroids[i - 1] + centroids[i]) / 2.0

        old = centroids.copy()
        for i in range(k):
            centroids[i] = _conditional_mean(boundaries[i], boundaries[i + 1], dim)

        if np.max(np.abs(centroids - old)) < 1e-7:
            break

    return centroids.astype(np.float32), boundaries.astype(np.float32)


class LloydMaxCodebook:
    """Precomputed codebook stored as MLX arrays for fast vectorized quantization."""

    def __init__(self, bits: int, dim: int):
        self.bits = bits
        self.k = 1 << bits
        centroids_np, boundaries_np = solve_lloyd_max(bits, dim)
        self.centroids = mx.array(centroids_np)    # [k]
        self.boundaries = mx.array(boundaries_np)  # [k+1]

    def quantize(self, x: mx.array) -> mx.array:
        """
        Vectorized quantization: map each scalar to nearest centroid index.
        x: any shape. Returns integer indices same shape.
        """
        # boundaries has shape [k+1], x has shape [...]
        # For each x, find bucket: how many boundaries is x >= ?
        # shape: [..., k+1]
        cmp = (x[..., None] >= self.boundaries[None, ...]).astype(mx.int32)
        # sum gives number of boundaries x exceeds, minus 1 = bucket index
        idx = mx.sum(cmp, axis=-1) - 1
        return mx.clip(idx, 0, self.k - 1)

    def dequantize(self, idx: mx.array) -> mx.array:
        """Look up centroid values for indices. idx: any shape of int."""
        return self.centroids[idx]
