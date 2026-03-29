/// Walsh-Hadamard Transform with a random sign-flip mask.
///
/// After applying this rotation to a unit-norm vector, each coordinate
/// independently follows a Beta distribution — the key property that
/// makes our universal codebook possible.
pub struct HadamardRotation {
    dim: usize,
    sign_mask: Vec<u64>, // bitfield: bit i = sign for coordinate i
}

impl HadamardRotation {
    /// Create a new rotation for vectors of length `dim` (must be power of 2).
    /// The sign mask is derived deterministically from `seed`.
    pub fn new(dim: usize, seed: u64) -> Self {
        assert!(dim.is_power_of_two(), "dim must be a power of 2");
        let sign_mask = generate_sign_mask(dim, seed);
        HadamardRotation { dim, sign_mask }
    }

    /// Apply the rotation in-place: sign flip → WHT → normalize by 1/sqrt(dim).
    pub fn apply(&self, v: &mut [f32]) {
        assert_eq!(v.len(), self.dim);
        // iterate over sign, and flip the sign of the vector
        self.sign_flip(v);
        // apply WHT butterfly loop
        Self::butterfly_and_sqrt(v, self.dim);
    }

    /// Inverse rotation (WHT is self-inverse up to scale, so same steps in reverse).
    pub fn apply_inverse(&self, v: &mut [f32]) {
        assert_eq!(v.len(), self.dim);
        Self::butterfly_and_sqrt(v, self.dim);
        self.sign_flip(v);
    }

    fn butterfly_and_sqrt(v: &mut [f32], dim: usize) {
        let mut stride = 1;
        while stride < dim {
            let mut i = 0;
            while i < dim {
                for j in i..i + stride {
                    let u = v[j];
                    let w = v[j + stride];
                    v[j] = u + w;
                    v[j + stride] = u - w;
                }
                i += stride * 2;
            }
            stride *= 2;
        }
        // sqrt division
        let norm = (dim as f32).sqrt();
        for x in v.iter_mut() {
            *x /= norm;
        }
    }

    /// Read the sign for coordinate i: +1 or -1.
    pub fn sign(&self, i: usize) -> f32 {
        let word = i / 64;
        let bit = i % 64;
        if (self.sign_mask[word] >> bit) & 1 == 1 {
            1.0
        } else {
            -1.0
        }
    }

    fn sign_flip(&self, v: &mut [f32]) {
        for i in 0..v.len() {
            v[i] *= self.sign(i);
        }
    }
}

/// Generate a deterministic sign mask using splitmix64.
fn generate_sign_mask(dim: usize, seed: u64) -> Vec<u64> {
    let words = (dim + 63) / 64;
    let mut state = seed;
    (0..words).map(|_| splitmix64(&mut state)).collect()
}

pub fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_recovers_original() {
        // Apply rotation then inverse rotation — must recover original within 1e-5.
        let dim = 128;
        let rotation = HadamardRotation::new(dim, 42);
        let original: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.1).sin()).collect();
        let mut v = original.clone();

        rotation.apply(&mut v);
        rotation.apply_inverse(&mut v);

        for (a, b) in original.iter().zip(v.iter()) {
            assert!((a - b).abs() < 1e-5, "got {b}, expected {a}");
        }
    }
}
