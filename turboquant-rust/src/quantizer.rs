use crate::lloyd_max::LloydMaxCodebook;
use crate::rotation::HadamardRotation;
use half::f16;

/// A compressed KV vector.
///
/// Memory layout for dim=128, bits=3:
///   - norm:    2 bytes (f16)
///   - padding: 2 bytes (to align indices to 4 bytes)
///   - indices: 48 bytes (128 indices × 3 bits = 384 bits, packed)
///   Total: 52 bytes vs 256 bytes in f16 → 4.9× compression
pub struct QuantizedVector {
    pub norm: f16,
    pub indices: Vec<u8>, // packed bit indices
}

/// Encode a KV vector:
///   1. Store L2 norm
///   2. Normalize to unit sphere
///   3. Apply rotation
///   4. Quantize each coordinate → index
///   5. Pack indices into bytes (3 bits each)
pub fn encode(
    v: &[f32],
    codebook: &LloydMaxCodebook,
    rotation: &HadamardRotation,
) -> QuantizedVector {
    let (qv, _) = encode_with_residual(v, codebook, rotation);
    qv
}

/// Like encode, but also returns the quantized coords in rotated space.
/// The residual = rotated_original - quantized_rotated (computed by caller).
pub fn encode_with_residual(
    v: &[f32],
    codebook: &LloydMaxCodebook,
    rotation: &HadamardRotation,
) -> (QuantizedVector, Vec<f32>) {
    let l2_norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    let mut rotated = v.iter().map(|x| x / l2_norm).collect::<Vec<f32>>();

    rotation.apply(&mut rotated);

    let indices = rotated
        .iter()
        .map(|x| codebook.quantize_scalar(*x))
        .collect::<Vec<u8>>();

    // quantized_rotated: centroid value for each coordinate, still in rotated space
    let quantized_rotated: Vec<f32> = indices
        .iter()
        .map(|&i| codebook.dequantize_scalar(i))
        .collect();

    let packed = pack_bits(&indices, codebook.bits);
    let qv = QuantizedVector {
        norm: f16::from_f32(l2_norm),
        indices: packed,
    };

    (qv, quantized_rotated)
}

/// Decode a compressed vector back to f32.
pub fn decode(
    qv: &QuantizedVector,
    codebook: &LloydMaxCodebook,
    rotation: &HadamardRotation,
) -> Vec<f32> {
    let count = (qv.indices.len() * 8) / codebook.bits as usize;
    let indices = unpack_bits(&qv.indices, codebook.bits, count);
    let mut coords = indices
        .iter()
        .map(|&i| codebook.dequantize_scalar(i))
        .collect::<Vec<f32>>();
    rotation.apply_inverse(&mut coords);
    coords.iter_mut().for_each(|x| *x *= f32::from(qv.norm));
    coords
}

/// Compute Q · K without fully materializing K as f32.
/// Keeps Q in f32, decodes K's centroids inline.
pub fn inner_product_compressed(
    q: &[f32],
    k: &QuantizedVector,
    codebook: &LloydMaxCodebook,
    rotation: &HadamardRotation,
) -> f32 {
    // For now: decode K then dot product.
    // Later optimization: fuse decode + dot in one pass.
    let k_decoded = decode(k, codebook, rotation);
    q.iter().zip(k_decoded.iter()).map(|(a, b)| a * b).sum()
}

/// Pack `indices` (values 0..2^bits) into a byte vec using `bits` bits per index.
pub fn pack_bits(indices: &[u8], bits: u8) -> Vec<u8> {
    let mut packed = Vec::new();
    let mut current_byte = 0u8;
    let mut bit_pos = 0;
    for &idx in indices {
        for i in 0..bits {
            let bit = (idx >> i) & 1;
            current_byte |= bit << bit_pos;
            bit_pos += 1;
            if bit_pos == 8 {
                packed.push(current_byte);
                current_byte = 0;
                bit_pos = 0;
            }
        }
    }
    if bit_pos > 0 {
        packed.push(current_byte);
    }
    packed
}

/// Unpack a byte vec back into indices of `bits` bits each.
pub fn unpack_bits(packed: &[u8], bits: u8, count: usize) -> Vec<u8> {
    let mut indices = Vec::with_capacity(count);
    let mut current_byte = 0u8;
    let mut bit_pos = 0;
    for &byte in packed {
        for i in 0..8 {
            if indices.len() >= count {
                break;
            }
            let bit = (byte >> i) & 1;
            current_byte |= bit << bit_pos;
            bit_pos += 1;
            if bit_pos == bits {
                indices.push(current_byte);
                current_byte = 0;
                bit_pos = 0;
            }
        }
    }
    indices
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lloyd_max::LloydMaxCodebook;
    use crate::rotation::HadamardRotation;

    fn random_unit_vec(dim: usize) -> Vec<f32> {
        // Deterministic "random" vector for testing.
        let v: Vec<f32> = (0..dim).map(|i| ((i as f32 + 1.0) * 0.7).sin()).collect();
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.iter().map(|x| x / norm).collect()
    }

    #[test]
    fn pack_unpack_roundtrip_small() {
        let indices: Vec<u8> = vec![5, 2, 7, 1, 4, 6, 3, 0];
        let packed = pack_bits(&indices, 3);
        assert_eq!(
            packed.len(),
            3,
            "8 × 3-bit indices should pack into 3 bytes"
        );
        let unpacked = unpack_bits(&packed, 3, indices.len());
        assert_eq!(indices, unpacked, "roundtrip failed");
    }

    #[test]
    fn pack_unpack_roundtrip_128() {
        let indices: Vec<u8> = (0..128u8).map(|i| i % 8).collect();
        let packed = pack_bits(&indices, 3);
        assert_eq!(
            packed.len(),
            48,
            "128 × 3-bit indices should pack into 48 bytes"
        );
        let unpacked = unpack_bits(&packed, 3, 128);
        assert_eq!(indices, unpacked, "128-index roundtrip failed");
    }

    #[test]
    fn encoded_size_is_52_bytes() {
        let dim = 128;
        let codebook = LloydMaxCodebook::solve(3, dim, 500);
        let rotation = HadamardRotation::new(dim, 42);
        let v = random_unit_vec(dim);
        let qv = encode(&v, &codebook, &rotation);
        // 2 bytes norm + 2 bytes padding + 48 bytes packed = 52
        let size = 2 + 2 + qv.indices.len();
        assert_eq!(size, 52, "expected 52 bytes, got {size}");
    }

    #[test]
    fn roundtrip_mse_matches_codebook() {
        let dim = 128;
        let codebook = LloydMaxCodebook::solve(3, dim, 500);
        let rotation = HadamardRotation::new(dim, 42);
        let v = random_unit_vec(dim);
        let qv = encode(&v, &codebook, &rotation);
        let decoded = decode(&qv, &codebook, &rotation);

        let mse: f32 = v
            .iter()
            .zip(decoded.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            / dim as f32;

        // Should be close to the codebook's theoretical MSE (~0.034).
        assert!(mse < 0.05, "roundtrip MSE = {mse:.4}, expected < 0.05");
    }
}
