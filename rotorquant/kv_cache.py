"""
RotorQuant KV Cache — pure MLX implementation compatible with mlx-lm.

Same mlx-lm KVCache interface as TurboQuantKVCache, using Cl(3,0) Clifford
rotor rotations instead of Walsh-Hadamard transforms.
"""

from turboquant.kv_cache import TurboQuantKVCache

from .clifford import CliffordRotation


class RotorQuantKVCache(TurboQuantKVCache):
    """
    Drop-in KV cache for mlx-lm using RotorQuant (Clifford rotor + Lloyd-Max)
    compression with bit-packed index storage.
    """

    def __init__(
        self,
        head_dim: int = 128,
        bits: int = 3,
        seed: int = 42,
        num_heads: int = 1,
    ):
        # Initialize codebook, packing, and cache buffers via base class, then
        # swap in CliffordRotation (works for any head_dim, not just powers of 2).
        from turboquant.lloyd_max import LloydMaxCodebook
        from turboquant.packing import packed_dim

        self.head_dim = head_dim
        # NOTE: Do NOT name this attribute `bits` — mlx_lm's scaled_dot_product_attention
        # checks `hasattr(cache, "bits")` to dispatch to QuantizedKVCache SDPA kernels.
        self.quant_bits = bits
        self.num_heads = num_heads
        self.packed_dim = packed_dim(head_dim, bits)
        self.rotation = CliffordRotation(head_dim, seed)
        self.codebook = LloydMaxCodebook(bits, head_dim)

        self._k_idx = None
        self._k_norm = None
        self._v_idx = None
        self._v_norm = None
        self._offset = 0
        self._dtype = None
