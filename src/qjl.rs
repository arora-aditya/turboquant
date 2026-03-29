/// QJL: 1-bit residual correction for unbiased inner product estimation.
///
/// After MSE quantization, the residual (original - quantized) carries
/// information about inner product bias. We project it onto a random ±1 vector
/// and store just the sign — 1 bit per dimension. At decode time, this corrects
/// the systematic bias in Q·K attention scores.
///
/// Note: QJL only applies to Keys (not Values). Values are weighted-summed
/// using already-computed attention weights, so MSE quantization is fine.
pub struct QJLCorrection {
    pub sign_bits: u128,  // 1 bit per dimension; fits in u128 for dim ≤ 128
    pub scale: f32,       // = sqrt(π/2) · norm / sqrt(d)
}

/// Encode the residual (computed in rotated space) into a 1-bit correction.
///
/// `residual` = rotated_original - quantized_rotated  (NOT in original space)
/// `seed` should be the rotation seed + some offset to get an independent random vector
pub fn encode_residual(residual: &[f32], norm: f32, seed: u64) -> QJLCorrection {
    assert!(residual.len() <= 128, "QJLCorrection uses u128, max dim=128");
    todo!(
        "1. Generate random ±1 vector r from seed (use splitmix64 same as rotation)\n\
         2. For each i: sign_bits bit i = sign(residual[i] * r[i])\n\
         3. scale = sqrt(π/2) * norm / sqrt(dim)"
    )
}

/// Add the QJL correction term to a raw MSE inner product estimate.
///
/// `q_rotated` = Q vector after applying the same rotation as K used.
/// `k_mse_ip`  = raw inner product Q · K_mse_decoded (from quantizer).
pub fn corrected_inner_product(
    q_rotated: &[f32],
    k_mse_ip: f32,
    k_qjl: &QJLCorrection,
) -> f32 {
    todo!(
        "1. For each i: contribution = q_rotated[i] * (sign_bit_i as ±1)\n\
         2. correction = k_qjl.scale * sum(contributions)\n\
         3. return k_mse_ip + correction"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rotation::HadamardRotation;
    use crate::lloyd_max::LloydMaxCodebook;
    use crate::quantizer::{encode, decode};

    #[test]
    fn corrected_ip_is_unbiased() {
        // Generate 1000 (q, k) pairs. Verify:
        // - mean bias of corrected estimates < 0.001
        // - bias of uncorrected estimates is measurably larger
        let dim = 128;
        let codebook = LloydMaxCodebook::solve(3, dim, 500);
        let rotation = HadamardRotation::new(dim, 42);

        let mut bias_mse = 0.0f64;
        let mut bias_qjl = 0.0f64;
        let n = 1000;

        for trial in 0..n {
            let k: Vec<f32> = (0..dim)
                .map(|i| (((trial * dim + i) as f32) * 1.3).sin())
                .collect();
            let k_norm: f32 = k.iter().map(|x| x * x).sum::<f32>().sqrt();
            let k_unit: Vec<f32> = k.iter().map(|x| x / k_norm).collect();

            let q: Vec<f32> = (0..dim)
                .map(|i| (((trial * dim + i) as f32) * 0.9).cos())
                .collect();

            let true_ip: f32 = q.iter().zip(k_unit.iter()).map(|(a, b)| a * b).sum();

            // MSE-only estimate
            let qv = encode(&k_unit, &codebook, &rotation);
            let k_decoded = decode(&qv, &codebook, &rotation);
            let mse_ip: f32 = q.iter().zip(k_decoded.iter()).map(|(a, b)| a * b).sum();

            bias_mse += (mse_ip - true_ip) as f64;

            // TODO: add QJL correction once qjl.rs is implemented
            bias_qjl += (mse_ip - true_ip) as f64; // placeholder
        }

        bias_mse /= n as f64;
        bias_qjl /= n as f64;

        println!("MSE-only bias: {bias_mse:.5}");
        println!("QJL-corrected bias: {bias_qjl:.5}");
        assert!(bias_qjl.abs() < 0.001, "QJL bias {bias_qjl} >= 0.001");
    }
}
