/// Optimal scalar quantizer for the Beta distribution that arises after
/// rotating a unit-norm vector with WHT.
///
/// The PDF of each coordinate after rotation (dim=d) is:
///   f(x) = C · (1 - x²)^((d-3)/2),  x ∈ [-1, 1]
/// where C is a normalizing constant.
///
/// Lloyd-Max finds the 2^bits centroids that minimize expected MSE under this PDF.
pub struct LloydMaxCodebook {
    pub bits: u8,
    pub centroids: Vec<f32>,   // 2^bits values, sorted ascending
    pub boundaries: Vec<f32>,  // 2^bits + 1 boundary points
}

impl LloydMaxCodebook {
    /// Solve the codebook by running iterative Lloyd-Max until convergence.
    /// `dim` is the head dimension (128 for Qwen2.5-7B).
    pub fn solve(bits: u8, dim: usize, iters: usize) -> Self {
        let k = 1usize << bits;
        todo!(
            "1. Initialize k centroids uniformly in [-1, 1]\n\
             2. Loop until convergence:\n\
             a. boundaries[i] = midpoint between centroids[i-1] and centroids[i]\n\
             b. centroids[i] = conditional mean of f(x) over [boundaries[i], boundaries[i+1]]\n\
             3. Use beta_pdf(x, dim) for numerical integration"
        )
    }

    /// Return the centroid index (0..2^bits) for scalar value x.
    pub fn quantize_scalar(&self, x: f32) -> u8 {
        todo!("binary search self.boundaries to find which bin x falls in")
    }

    /// Return the centroid value for index idx.
    pub fn dequantize_scalar(&self, idx: u8) -> f32 {
        self.centroids[idx as usize]
    }

    /// Expected MSE under the Beta distribution.
    pub fn mse(&self, dim: usize) -> f64 {
        todo!("numerically integrate (x - centroid(x))^2 * beta_pdf(x, dim) over [-1, 1]")
    }
}

/// Beta PDF for a single coordinate after WHT rotation of a unit-norm d-dim vector.
/// f(x) ∝ (1 - x²)^((d-3)/2)
pub fn beta_pdf(x: f64, dim: usize) -> f64 {
    let exponent = (dim as f64 - 3.0) / 2.0;
    let val = 1.0 - x * x;
    if val <= 0.0 { 0.0 } else { val.powf(exponent) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codebook_3bit_mse_matches_paper() {
        // Paper Table 1: MSE at 3-bit ≈ 0.034 for d=128.
        let codebook = LloydMaxCodebook::solve(3, 128, 500);
        let mse = codebook.mse(128);
        assert!(
            (mse - 0.034).abs() < 0.001,
            "3-bit MSE = {mse:.4}, expected ~0.034"
        );
    }

    #[test]
    fn centroids_are_symmetric() {
        let codebook = LloydMaxCodebook::solve(3, 128, 500);
        let k = codebook.centroids.len();
        for i in 0..k / 2 {
            let a = codebook.centroids[i];
            let b = codebook.centroids[k - 1 - i];
            assert!((a + b).abs() < 1e-5, "centroids not symmetric: {a} + {b} != 0");
        }
    }
}
