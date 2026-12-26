"""
Vectorized bit-packing utilities for quantized KV cache indices in MLX.

Supports exact bit-packing for 2-bit, 3-bit, and 4-bit indices into uint8
storage (with uint8 pass-through for other bit widths).

For 3-bit indices with dim=128:
  128 indices × 3 bits = 384 bits = 48 uint8 bytes (8 indices per 3 bytes).
  Combined with a 2-byte float16 norm: 50 bytes/vector vs 256 bytes in f16 (5.12×).
"""

import mlx.core as mx


def packed_dim(dim: int, bits: int) -> int:
    """Return the packed byte width along the last axis for `dim` indices."""
    if bits == 3:
        groups = (dim + 7) // 8
        return groups * 3
    if bits == 4:
        return (dim + 1) // 2
    if bits == 2:
        return (dim + 3) // 4
    return dim


def pack_indices(indices: mx.array, bits: int) -> mx.array:
    """
    Bit-pack integer indices of shape [..., dim] into uint8 of shape [..., packed_dim].
    Values must be in [0, 2^bits - 1].
    """
    idx = indices.astype(mx.uint8)
    dim = idx.shape[-1]

    if bits == 3:
        rem = dim % 8
        if rem != 0:
            pad_width = [(0, 0)] * (idx.ndim - 1) + [(0, 8 - rem)]
            idx = mx.pad(idx, pad_width)
        g = idx.reshape(idx.shape[:-1] + (-1, 8))
        i0, i1, i2, i3, i4, i5, i6, i7 = (g[..., j] for j in range(8))
        b0 = i0 | (i1 << 3) | ((i2 & 0x3) << 6)
        b1 = (i2 >> 2) | (i3 << 1) | (i4 << 4) | ((i5 & 0x1) << 7)
        b2 = (i5 >> 1) | (i6 << 2) | (i7 << 5)
        return mx.stack([b0, b1, b2], axis=-1).reshape(idx.shape[:-1] + (-1,))

    if bits == 4:
        if dim % 2 != 0:
            pad_width = [(0, 0)] * (idx.ndim - 1) + [(0, 1)]
            idx = mx.pad(idx, pad_width)
        g = idx.reshape(idx.shape[:-1] + (-1, 2))
        return (g[..., 0] & 0xF) | ((g[..., 1] & 0xF) << 4)

    if bits == 2:
        rem = dim % 4
        if rem != 0:
            pad_width = [(0, 0)] * (idx.ndim - 1) + [(0, 4 - rem)]
            idx = mx.pad(idx, pad_width)
        g = idx.reshape(idx.shape[:-1] + (-1, 4))
        return (
            (g[..., 0] & 0x3)
            | ((g[..., 1] & 0x3) << 2)
            | ((g[..., 2] & 0x3) << 4)
            | ((g[..., 3] & 0x3) << 6)
        )

    return idx


def unpack_indices(packed: mx.array, bits: int, dim: int) -> mx.array:
    """
    Unpack uint8 array of shape [..., packed_dim] back to uint8 indices of shape [..., dim].
    """
    if bits == 3:
        g = packed.reshape(packed.shape[:-1] + (-1, 3))
        b0, b1, b2 = g[..., 0], g[..., 1], g[..., 2]
        i0 = b0 & 0x7
        i1 = (b0 >> 3) & 0x7
        i2 = ((b0 >> 6) & 0x3) | ((b1 & 0x1) << 2)
        i3 = (b1 >> 1) & 0x7
        i4 = (b1 >> 4) & 0x7
        i5 = ((b1 >> 7) & 0x1) | ((b2 & 0x3) << 1)
        i6 = (b2 >> 2) & 0x7
        i7 = (b2 >> 5) & 0x7
        out = mx.stack([i0, i1, i2, i3, i4, i5, i6, i7], axis=-1)
        out = out.reshape(packed.shape[:-1] + (-1,))
        return out[..., :dim]

    if bits == 4:
        i0 = packed & 0xF
        i1 = (packed >> 4) & 0xF
        out = mx.stack([i0, i1], axis=-1).reshape(packed.shape[:-1] + (-1,))
        return out[..., :dim]

    if bits == 2:
        i0 = packed & 0x3
        i1 = (packed >> 2) & 0x3
        i2 = (packed >> 4) & 0x3
        i3 = (packed >> 6) & 0x3
        out = mx.stack([i0, i1, i2, i3], axis=-1).reshape(packed.shape[:-1] + (-1,))
        return out[..., :dim]

    return packed[..., :dim]
