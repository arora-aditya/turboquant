"""
Walsh-Hadamard Transform with random sign flip — pure MLX.

After applying this rotation to a unit-norm vector, each coordinate
independently follows a Beta distribution, enabling our universal codebook.
"""

import mlx.core as mx
import numpy as np


def _splitmix64(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return state, z ^ (z >> 31)


def _make_sign_mask(dim: int, seed: int) -> np.ndarray:
    """Generate ±1 sign array deterministically from seed."""
    signs = np.ones(dim, dtype=np.float32)
    state = seed
    for i in range(0, dim, 64):
        state, word = _splitmix64(state)
        for b in range(min(64, dim - i)):
            if (word >> b) & 1 == 0:
                signs[i + b] = -1.0
    return signs


class HadamardRotation:
    """
    Randomized Walsh-Hadamard Transform for MLX arrays.
    dim must be a power of 2 (128 for Qwen2.5-7B heads).
    """

    def __init__(self, dim: int, seed: int):
        assert dim & (dim - 1) == 0, "dim must be a power of 2"
        self.dim = dim
        self.scale = 1.0 / np.sqrt(dim)
        signs_np = _make_sign_mask(dim, seed)
        self.signs = mx.array(signs_np)  # shape [dim]

    def apply(self, v: mx.array) -> mx.array:
        """
        Forward rotation: sign flip → WHT → normalize.
        v: shape [..., dim]
        """
        v = v * self.signs
        v = _wht(v)
        return v * self.scale

    def apply_inverse(self, v: mx.array) -> mx.array:
        """
        Inverse rotation: WHT → normalize → undo sign flip.
        """
        v = _wht(v)
        v = v * self.scale
        return v * self.signs


def _wht(v: mx.array) -> mx.array:
    """
    In-place Walsh-Hadamard Transform via butterfly loop.
    v: shape [..., dim], last dim must be power of 2.
    """
    dim = v.shape[-1]
    stride = 1
    while stride < dim:
        # reshape to expose stride pairs: [..., dim//(2*stride), 2, stride]
        shape = v.shape[:-1] + (dim // (2 * stride), 2, stride)
        v = v.reshape(shape)
        a = v[..., 0, :]   # shape [..., groups, stride]
        b = v[..., 1, :]
        v = mx.stack([a + b, a - b], axis=-2)  # [..., groups, 2, stride]
        v = v.reshape(v.shape[:-3] + (dim,))
        stride *= 2
    return v
