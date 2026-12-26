"""
TurboQuant KV Cache — pure MLX implementation compatible with mlx-lm.

Stores keys and values as bit-packed, compressed MLX arrays:
  - Rotation: randomized Walsh-Hadamard Transform (WHT)
  - Quantization: offline Lloyd-Max codebook for the Beta marginal distribution
  - Storage: bit-packed uint8 indices (48 bytes for dim=128 at 3-bit) + float16 norms (2 bytes)
"""

import mlx.core as mx

from .lloyd_max import LloydMaxCodebook
from .packing import pack_indices, packed_dim, unpack_indices
from .rotation import HadamardRotation

try:
    from mlx_lm.models.cache import create_attention_mask as _create_attention_mask
except ImportError:
    _create_attention_mask = None


class TurboQuantKVCache:
    """
    Drop-in KV cache for mlx-lm using TurboQuant compression.

    Implements the mlx-lm KVCache interface (`update_and_fetch`, `offset`,
    `state`, `meta_state`, `is_trimmable`, `trim`, `make_mask`, `size`,
    `empty`, `nbytes`).

    Usage with mlx-lm:
        from mlx_lm import load, generate
        from turboquant import TurboQuantKVCache

        model, tokenizer = load("mlx-community/Qwen2.5-7B-Instruct-4bit")
        cache = [TurboQuantKVCache(head_dim=128, bits=3, seed=42 + i) for i in range(len(model.layers))]
        out = generate(model, tokenizer, prompt="Hello!", prompt_cache=cache)
    """

    step = 256

    def __init__(
        self,
        head_dim: int = 128,
        bits: int = 3,
        seed: int = 42,
        num_heads: int = 1,
    ):
        self.head_dim = head_dim
        # NOTE: Do NOT name this attribute `bits` — mlx_lm's scaled_dot_product_attention
        # checks `hasattr(cache, "bits")` to dispatch to QuantizedKVCache SDPA kernels.
        self.quant_bits = bits
        self.num_heads = num_heads
        self.packed_dim = packed_dim(head_dim, bits)
        self.rotation = HadamardRotation(head_dim, seed)
        self.codebook = LloydMaxCodebook(bits, head_dim)

        self._k_idx: mx.array | None = None
        self._k_norm: mx.array | None = None
        self._v_idx: mx.array | None = None
        self._v_norm: mx.array | None = None
        self._offset = 0
        self._dtype = None

    def _compress(self, x: mx.array) -> tuple[mx.array, mx.array]:
        """
        Compress a tensor of vectors.
        x: [..., head_dim]
        Returns: (packed_indices [..., packed_dim] uint8, norms [..., 1] float16)
        """
        x_f32 = x.astype(mx.float32)
        norm = mx.sqrt(mx.sum(x_f32 * x_f32, axis=-1, keepdims=True))
        norm = mx.maximum(norm, 1e-8)
        x_unit = x_f32 / norm
        x_rot = self.rotation.apply(x_unit)
        indices = self.codebook.quantize(x_rot)
        packed = pack_indices(indices, self.quant_bits)
        return packed, norm.astype(mx.float16)

    def _decompress(self, packed: mx.array, norms: mx.array) -> mx.array:
        """
        Decompress back to original tensor dtype (or float32 if unset).
        packed: [..., packed_dim] uint8, norms: [..., 1] float16
        """
        indices = unpack_indices(packed, self.quant_bits, self.head_dim)
        coords = self.codebook.dequantize(indices)
        coords = self.rotation.apply_inverse(coords)
        out = coords * norms.astype(mx.float32)
        if self._dtype is not None and out.dtype != self._dtype:
            out = out.astype(self._dtype)
        return out

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array]:
        """
        Compress and append new KV pairs, returning the full decompressed cache.
        keys/values: [batch, n_kv_heads, seq, head_dim] (mlx-lm convention).
        """
        prev = self._offset
        num_steps = keys.shape[2]
        self._dtype = keys.dtype

        k_idx, k_norm = self._compress(keys)
        v_idx, v_norm = self._compress(values)

        if self._k_idx is None or (prev + num_steps) > self._k_idx.shape[2]:
            B, n_kv_heads = keys.shape[0], keys.shape[1]
            n_steps = (self.step + num_steps - 1) // self.step
            alloc = n_steps * self.step
            idx_shape = (B, n_kv_heads, alloc, self.packed_dim)
            norm_shape = (B, n_kv_heads, alloc, 1)

            new_k_idx = mx.zeros(idx_shape, dtype=mx.uint8)
            new_k_norm = mx.zeros(norm_shape, dtype=mx.float16)
            new_v_idx = mx.zeros(idx_shape, dtype=mx.uint8)
            new_v_norm = mx.zeros(norm_shape, dtype=mx.float16)

            if self._k_idx is not None:
                if prev % self.step != 0:
                    self._k_idx = self._k_idx[..., :prev, :]
                    self._k_norm = self._k_norm[..., :prev, :]
                    self._v_idx = self._v_idx[..., :prev, :]
                    self._v_norm = self._v_norm[..., :prev, :]
                self._k_idx = mx.concatenate([self._k_idx, new_k_idx], axis=2)
                self._k_norm = mx.concatenate([self._k_norm, new_k_norm], axis=2)
                self._v_idx = mx.concatenate([self._v_idx, new_v_idx], axis=2)
                self._v_norm = mx.concatenate([self._v_norm, new_v_norm], axis=2)
            else:
                self._k_idx, self._k_norm = new_k_idx, new_k_norm
                self._v_idx, self._v_norm = new_v_idx, new_v_norm

        self._offset += num_steps
        self._k_idx[..., prev : self._offset, :] = k_idx
        self._k_norm[..., prev : self._offset, :] = k_norm
        self._v_idx[..., prev : self._offset, :] = v_idx
        self._v_norm[..., prev : self._offset, :] = v_norm

        return self.fetch()

    def update(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        """Alias for `update_and_fetch`."""
        return self.update_and_fetch(keys, values)

    def fetch(self) -> tuple[mx.array | None, mx.array | None]:
        """Return full decompressed keys and values for active tokens."""
        if self._k_idx is None or self._offset == 0:
            return None, None

        k_out = self._decompress(
            self._k_idx[..., : self._offset, :],
            self._k_norm[..., : self._offset, :],
        )
        v_out = self._decompress(
            self._v_idx[..., : self._offset, :],
            self._v_norm[..., : self._offset, :],
        )
        return k_out, v_out

    @property
    def offset(self) -> int:
        return self._offset

    @offset.setter
    def offset(self, value: int) -> None:
        self._offset = int(value)

    def size(self) -> int:
        return self._offset

    def empty(self) -> bool:
        return self._k_idx is None or self._offset == 0

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n = min(self._offset, n)
        self._offset -= n
        return n

    @property
    def state(self):
        if self.empty():
            return []
        if self._offset == self._k_idx.shape[2]:
            return (self._k_idx, self._k_norm, self._v_idx, self._v_norm)
        return (
            self._k_idx[..., : self._offset, :],
            self._k_norm[..., : self._offset, :],
            self._v_idx[..., : self._offset, :],
            self._v_norm[..., : self._offset, :],
        )

    @state.setter
    def state(self, v) -> None:
        if v is None or len(v) == 0:
            self._k_idx = None
            self._k_norm = None
            self._v_idx = None
            self._v_norm = None
            self._offset = 0
        else:
            self._k_idx, self._k_norm, self._v_idx, self._v_norm = v
            self._offset = self._k_idx.shape[2]

    @property
    def meta_state(self) -> str:
        return ""

    @meta_state.setter
    def meta_state(self, v) -> None:
        if v is not None and v:
            raise ValueError("This cache has no meta_state but a meta_state was set.")

    def make_mask(self, *args, **kwargs):
        if _create_attention_mask is not None:
            return _create_attention_mask(*args, offset=self._offset, **kwargs)
        N = args[0] if args else kwargs.get("N", 1)
        return None if N == 1 else "causal"

    @property
    def nbytes(self) -> int:
        """Total allocated bytes in the compressed buffers."""
        if self._k_idx is None:
            return 0
        return (
            self._k_idx.nbytes
            + self._k_norm.nbytes
            + self._v_idx.nbytes
            + self._v_norm.nbytes
        )

    def memory_bytes(self) -> int:
        """Active bytes used by currently stored tokens."""
        if self.empty():
            return 0
        return sum(arr.nbytes for arr in self.state)

    def memory_mb(self) -> float:
        return self.memory_bytes() / (1024 * 1024)

    def __len__(self) -> int:
        return self._offset
