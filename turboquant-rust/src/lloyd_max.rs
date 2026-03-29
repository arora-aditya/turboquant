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
    pub centroids: Vec<f32>,  // 2^bits values, sorted ascending
    pub boundaries: Vec<f32>, // 2^bits + 1 boundary points
}

impl LloydMaxCodebook {
    /// Solve the codebook by running iterative Lloyd-Max until convergence.
    /// `dim` is the head dimension (128 for Qwen2.5-7B).
    pub fn solve(bits: u8, dim: usize, iters: usize) -> Self {
        let k = 1usize << bits;
        let mut centroids: Vec<f32> = (0..k)
            .map(|i| -1.0 + (2.0 * (i as f32 + 0.5)) / k as f32)
            .collect();
        let mut boundaries = vec![0.0; k + 1];
        for _ in 0..iters {
            // a. boundaries[i] = midpoint between centroids[i-1] and centroids[i]
            boundaries[0] = -1.0;
            boundaries[k] = 1.0;
            for i in 1..k {
                boundaries[i] = (centroids[i - 1] + centroids[i]) / 2.0;
            }
            // b. centroids[i] = conditional mean of f(x) over [boundaries[i], boundaries[i+1]]
            let old = centroids.clone();
            for i in 0..k {
                centroids[i] = conditional_mean(boundaries[i], boundaries[i + 1], dim);
            }
            // c. check for convergence
            let max_change = old
                .iter()
                .zip(centroids.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            if max_change < 1e-6 {
                break;
            }
        }
        LloydMaxCodebook {
            bits,
            centroids,
            boundaries,
        }
    }

    /// Return the centroid index (0..2^bits) for scalar value x.
    pub fn quantize_scalar(&self, x: f32) -> u8 {
        let idx = self
            .boundaries
            .partition_point(|&b| b <= x)
            .saturating_sub(1);
        (idx.min(self.centroids.len() - 1)) as u8
    }

    /// Return the centroid value for index idx.
    pub fn dequantize_scalar(&self, idx: u8) -> f32 {
        self.centroids[idx as usize]
    }

    /// Expected MSE under the Beta distribution.
    pub fn mse(&self, dim: usize) -> f64 {
        let steps = 10000;
        let dx = 2.0 / steps as f64;
        let mut total_error = 0.0f64;
        let mut total_weight = 0.0f64;
        for i in 0..steps {
            let x = -1.0 + (i as f64 + 0.5) * dx;
            let fx = beta_pdf(x, dim);
            let idx = self.quantize_scalar(x as f32) as usize;
            let c = self.centroids[idx] as f64;
            total_error += (x - c).powi(2) * fx * dx;
            total_weight += fx * dx;
        }
        (total_error / total_weight) * dim as f64
    }
}

/// Beta PDF for a single coordinate after WHT rotation of a unit-norm d-dim vector.
/// f(x) ∝ (1 - x²)^((d-3)/2)
pub fn beta_pdf(x: f64, dim: usize) -> f64 {
    let exponent = (dim as f64 - 3.0) / 2.0;
    let val = 1.0 - x * x;
    if val <= 0.0 {
        0.0
    } else {
        val.powf(exponent)
    }
}

fn conditional_mean(a: f32, b: f32, dim: usize) -> f32 {
    let steps = 1000;
    let dx = (b - a) / steps as f32;
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for i in 0..steps {
        let x = a as f64 + (i as f64 + 0.5) * dx as f64;
        let fx = beta_pdf(x, dim);
        num += x * fx * dx as f64;
        den += fx * dx as f64;
    }
    if den < 1e-30 {
        0.0
    } else {
        (num / den) as f32
    }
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
            assert!(
                (a + b).abs() < 1e-5,
                "centroids not symmetric: {a} + {b} != 0"
            );
        }
    }
}
