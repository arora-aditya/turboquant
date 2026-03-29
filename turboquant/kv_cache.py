"""
TurboQuant KV Cache — pure MLX implementation.

Stores keys and values as compressed MLX arrays.
Keys: WHT rotation + Lloyd-Max 3-bit quantization
Values: same (no QJL needed for values)
"""

import mlx.core as mx
import numpy as np
from .rotation import HadamardRotation
from .lloyd_max import LloydMaxCodebook


class TurboQuantKVCache:
    """
    Drop-in KV cache for mlx-lm using TurboQuant compression.

    Usage:
        cache = TurboQuantKVCache(head_dim=128, bits=3, seed=42)
        cache.update(keys, values)          # keys/values: [batch, heads, seq, dim]
        k_out, v_out = cache.fetch()
    """

    def __init__(self, head_dim: int = 128, bits: int = 3, seed: int = 42, num_heads: int = 1):
        self.head_dim = head_dim
        self.bits = bits
        self.num_heads = num_heads
        self.rotation = HadamardRotation(head_dim, seed)
        self.codebook = LloydMaxCodebook(bits, head_dim)

        # Storage: list of compressed tensors, one per update step
        # Each entry: dict with 'k_idx' [heads, seq, dim] int8 and 'k_norm', 'v_idx', 'v_norm'
        self._keys: list[dict] = []
        self._values: list[dict] = []
        self._offset = 0  # total tokens stored

    def _compress(self, x: mx.array) -> tuple[mx.array, mx.array]:
        """
        Compress a tensor of vectors.
        x: [..., dim]
        Returns: (indices [..., dim] int8, norms [..., 1] float16)
        """
        norm = mx.sqrt(mx.sum(x * x, axis=-1, keepdims=True))
        norm = mx.maximum(norm, 1e-8)
        x_unit = x / norm
        x_rot = self.rotation.apply(x_unit)
        indices = self.codebook.quantize(x_rot).astype(mx.uint8)
        return indices, norm.astype(mx.float16)

    def _decompress(self, indices: mx.array, norms: mx.array) -> mx.array:
        """
        Decompress back to float32 vectors.
        indices: [..., dim] uint8, norms: [..., 1] float16
        """
        coords = self.codebook.dequantize(indices)
        coords = self.rotation.apply_inverse(coords)
        return coords * norms.astype(mx.float32)

    def update(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        """
        Compress and store new KV pairs, return full decompressed cache.
        keys/values: [batch, heads, seq, dim]  (mlx-lm convention)
        Returns: full keys and values for attention computation.
        """
        k_idx, k_norm = self._compress(keys)
        v_idx, v_norm = self._compress(values)

        self._keys.append({'idx': k_idx, 'norm': k_norm})
        self._values.append({'idx': v_idx, 'norm': v_norm})
        self._offset += keys.shape[2]

        return self.fetch()

    def fetch(self) -> tuple[mx.array, mx.array]:
        """Return full decompressed keys and values."""
        if not self._keys:
            return None, None

        all_k = mx.concatenate(
            [self._decompress(e['idx'], e['norm']) for e in self._keys], axis=2
        )
        all_v = mx.concatenate(
            [self._decompress(e['idx'], e['norm']) for e in self._values], axis=2
        )
        return all_k, all_v

    def memory_bytes(self) -> int:
        """Total bytes used by compressed storage."""
        total = 0
        for e in self._keys + self._values:
            total += e['idx'].nbytes + e['norm'].nbytes
        return total

    def memory_mb(self) -> float:
        return self.memory_bytes() / (1024 * 1024)

    @property
    def offset(self) -> int:
        return self._offset

    def __len__(self) -> int:
        return self._offset
