"""
Clifford algebra Cl(3,0) rotor operations — pure MLX.

Key idea: instead of a full d×d rotation matrix (O(d²) params, O(d²) FMAs),
use rotors from Cl(3,0). Each rotor acts on a group of 3 dimensions via the
sandwich product R x R̃, using constant work per 3D block.

A rotor R = exp(B/2) where B is a bivector (e12, e13, e23 components).
R has the form [r0, 0, 0, 0, r12, r13, r23, 0] in the 8-component multivector basis.
The sandwich product R x R̃ maps grade-1 vectors to grade-1 vectors (pure SO(3) rotation).

For dimensions not divisible by 3 (e.g., d=128):
  Group the first (dim // 3) * 3 coordinates into 3D triples (42 groups = 126 dims
  for d=128) and leave the trailing (dim % 3) coordinates unrotated (identity
  pass-through). This preserves orthogonality and exact invertibility for every dim.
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
    if num_groups == 0:
        return mx.zeros((0, 4), dtype=mx.float32)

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

    Returns: [..., num_groups, 3]    — rotated vectors

    A unit rotor [r0, r12, r13, r23] corresponds to an orthogonal 3×3 matrix in SO(3).
    """
    r0  = rotors[..., 0:1]   # [num_groups, 1]
    r12 = rotors[..., 1:2]
    r13 = rotors[..., 2:3]
    r23 = rotors[..., 3:4]

    # 3×3 rotation matrix from unit rotor components:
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
    R22 = r0*r0 - r12*r12 - r13*r13 + r23*r23

    x1 = x_grouped[..., 0:1]  # [..., num_groups, 1]
    x2 = x_grouped[..., 1:2]
    x3 = x_grouped[..., 2:3]

    y1 = R00*x1 + R01*x2 + R02*x3
    y2 = R10*x1 + R11*x2 + R12*x3
    y3 = R20*x1 + R21*x2 + R22*x3

    return mx.concatenate([y1, y2, y3], axis=-1)  # [..., num_groups, 3]


class CliffordRotation:
    """
    RotorQuant rotation: partition the first (dim // 3) * 3 dimensions into
    triples and apply independent Cl(3,0) rotors to each triple. Any trailing
    (dim % 3) coordinates are left unrotated (identity pass-through) so the
    overall transform is strictly orthogonal and invertible for all dim.
    """

    def __init__(self, dim: int, seed: int):
        assert dim >= 1, "dim must be >= 1"
        self.dim = dim
        self.num_groups = dim // 3
        self.rotated_dim = self.num_groups * 3
        self.remainder = dim - self.rotated_dim
        self.rotors = make_rotors(self.num_groups, seed)  # [num_groups, 4]
        self.inv_rotors = self.rotors * mx.array([1.0, -1.0, -1.0, -1.0], dtype=mx.float32)

    def _apply_rotors(self, v: mx.array, rotors: mx.array) -> mx.array:
        if self.num_groups == 0:
            return v

        head = v[..., : self.rotated_dim]
        grouped = head.reshape(v.shape[:-1] + (self.num_groups, 3))
        rotated = rotor_sandwich(grouped, rotors)
        out_head = rotated.reshape(v.shape[:-1] + (self.rotated_dim,))

        if self.remainder == 0:
            return out_head

        tail = v[..., self.rotated_dim :]
        return mx.concatenate([out_head, tail], axis=-1)

    def apply(self, v: mx.array) -> mx.array:
        """Forward rotation: v [..., dim] → [..., dim]."""
        return self._apply_rotors(v, self.rotors)

    def apply_inverse(self, v: mx.array) -> mx.array:
        """Inverse rotation using reverse rotors R̃ = [r0, -r12, -r13, -r23]."""
        return self._apply_rotors(v, self.inv_rotors)
