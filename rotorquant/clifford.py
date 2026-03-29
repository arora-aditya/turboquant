"""
Clifford algebra Cl(3,0) rotor operations — pure MLX.

Key idea: instead of a full d×d rotation matrix (O(d²) params, O(d²) FMAs),
use rotors from Cl(3,0). Each rotor acts on a group of 3 dimensions via the
sandwich product R x R̃, using only ~100 multiply-adds regardless of d.

A rotor R = exp(B/2) where B is a bivector (e12, e13, e23 components).
R has the form [r0, 0, 0, 0, r12, r13, r23, 0] in the 8-component multivector basis.
The sandwich product RxR̃ maps grade-1 vectors to grade-1 vectors (pure rotation).

For d=128: group into 128//3 = 42 groups (with 2 dims zero-padded to make 45 groups × 3 = 135).
"""

import mlx.core as mx
import numpy as np


def _splitmix64(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return state, z ^ (z >> 31)


def make_rotors(num_groups: int, seed: int) -> mx.array:
    """
    Generate num_groups random unit rotors from seed.
    Each rotor has 4 parameters [r0, r12, r13, r23] with r0² + r12² + r13² + r23² = 1.
    Returns: [num_groups, 4] float32.
    """
    state = seed
    params = []
    for _ in range(num_groups):
        # draw 4 floats from splitmix64, normalize to unit sphere
        floats = []
        for _ in range(4):
            state, word = _splitmix64(state)
            # map uint64 to float in [-1, 1] via reinterpret as signed
            signed = word if word < 2**63 else word - 2**64
            f = float(signed) / float(2**63)
            floats.append(f)
        v = np.array(floats, dtype=np.float32)
        norm = np.linalg.norm(v)
        if norm < 1e-8:
            v = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        else:
            v = v / norm
        params.append(v)
    return mx.array(np.stack(params))  # [num_groups, 4]


def rotor_sandwich(x_grouped: mx.array, rotors: mx.array) -> mx.array:
    """
    Apply rotor sandwich product R x R̃ to each group of 3 dimensions.

    x_grouped: [..., num_groups, 3]  — input vectors, grouped
    rotors:    [num_groups, 4]       — [r0, r12, r13, r23] per group

    Returns: [..., num_groups, 3]   — rotated vectors

    The sandwich product for a grade-1 vector x = [x1, x2, x3]:
    R = r0 + r12*e12 + r13*e13 + r23*e23
    R̃ = r0 - r12*e12 - r13*e13 - r23*e23   (reverse)
    y = R x R̃  (stays grade-1)

    Expanded (grade-1 output only):
    y1 = (r0²+r12²-r13²-r23²)x1 + 2(r12*r13-r0*r23)x2  + 2(r12*r23+r0*r13)x3...

    Actually cleaner to use the rotation matrix form of the rotor.
    A unit rotor [r0, r12, r13, r23] corresponds to a 3×3 rotation matrix.
    """
    r0  = rotors[..., 0:1]   # [num_groups, 1]
    r12 = rotors[..., 1:2]
    r13 = rotors[..., 2:3]
    r23 = rotors[..., 3:4]

    # 3×3 rotation matrix from rotor components (same as quaternion → rotation matrix)
    # [row, col]:
    # R = [[r0²+r12²-r13²-r23²,  2(r12*r13-r0*r23),   2(r12*r23+r0*r13)],
    #      [2(r12*r13+r0*r23),   r0²-r12²+r13²-r23²,  2(r13*r23-r0*r12)],
    #      [2(r12*r23-r0*r13),   2(r13*r23+r0*r12),   r0²-r12²-r13²+r23²]]

    R00 = r0*r0 + r12*r12 - r13*r13 - r23*r23
    R01 = 2*(r12*r13 - r0*r23)
    R02 = 2*(r12*r23 + r0*r13)
    R10 = 2*(r12*r13 + r0*r23)
    R11 = r0*r0 - r12*r12 + r13*r13 - r23*r23
    R12 = 2*(r13*r23 - r0*r12)
    R20 = 2*(r12*r23 - r0*r13)
    R21 = 2*(r13*r23 + r0*r12)
    R22 = r0*r0 - r12*r12 - r13*r23 + r23*r23

    x1 = x_grouped[..., 0:1]  # [..., num_groups, 1]
    x2 = x_grouped[..., 1:2]
    x3 = x_grouped[..., 2:3]

    y1 = R00*x1 + R01*x2 + R02*x3
    y2 = R10*x1 + R11*x2 + R12*x3
    y3 = R20*x1 + R21*x2 + R22*x3

    return mx.concatenate([y1, y2, y3], axis=-1)  # [..., num_groups, 3]


class CliffordRotation:
    """
    RotorQuant rotation: group d dimensions into groups of 3, apply per-group rotors.
    """

    def __init__(self, dim: int, seed: int):
        self.dim = dim
        # Pad dim to next multiple of 3
        self.padded_dim = ((dim + 2) // 3) * 3
        self.num_groups = self.padded_dim // 3
        self.rotors = make_rotors(self.num_groups, seed)  # [num_groups, 4]

    def apply(self, v: mx.array) -> mx.array:
        """v: [..., dim] → [..., dim]"""
        # Pad if needed
        if self.padded_dim != self.dim:
            pad_width = [(0, 0)] * (v.ndim - 1) + [(0, self.padded_dim - self.dim)]
            v = mx.pad(v, pad_width)

        shape = v.shape
        grouped = v.reshape(shape[:-1] + (self.num_groups, 3))
        rotated = rotor_sandwich(grouped, self.rotors)
        out = rotated.reshape(shape[:-1] + (self.padded_dim,))

        if self.padded_dim != self.dim:
            out = out[..., :self.dim]
        return out

    def apply_inverse(self, v: mx.array) -> mx.array:
        """Inverse = transpose of rotation matrix = use R̃ x R (swap rotor order)."""
        # For a rotor R, the inverse is R̃ = [r0, -r12, -r13, -r23]
        inv_rotors = self.rotors * mx.array([1.0, -1.0, -1.0, -1.0])

        if self.padded_dim != self.dim:
            pad_width = [(0, 0)] * (v.ndim - 1) + [(0, self.padded_dim - self.dim)]
            v = mx.pad(v, pad_width)

        shape = v.shape
        grouped = v.reshape(shape[:-1] + (self.num_groups, 3))
        rotated = rotor_sandwich(grouped, inv_rotors)
        out = rotated.reshape(shape[:-1] + (self.padded_dim,))

        if self.padded_dim != self.dim:
            out = out[..., :self.dim]
        return out
