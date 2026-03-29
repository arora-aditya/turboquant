use crate::lloyd_max::LloydMaxCodebook;
use crate::qjl::{corrected_inner_product, encode_residual, QJLCorrection};
use crate::quantizer::{
    decode, encode, encode_with_residual, inner_product_compressed, QuantizedVector,
};
use crate::rotation::HadamardRotation;
use pyo3::prelude::*;

/// A KV cache that stores compressed keys and values.
///
/// Keys: compressed with MSE quantization + QJL correction
///       (they participate in Q·K inner products → bias matters)
/// Values: compressed with MSE quantization only
///         (they're weighted-summed after attention weights are computed → bias doesn't matter)
#[pyclass]
pub struct TurboQuantKVCache {
    keys: Vec<QuantizedVector>,
    key_corrections: Vec<QJLCorrection>, // 1-bit residual for each key
    values: Vec<QuantizedVector>,
    rotation: HadamardRotation,
    codebook: LloydMaxCodebook,
    pub head_dim: usize,
    pub bits: u8,
    seed: u64,
}

impl TurboQuantKVCache {
    pub fn new(head_dim: usize, bits: u8, seed: u64) -> Self {
        let codebook = LloydMaxCodebook::solve(bits, head_dim, 500);
        let rotation = HadamardRotation::new(head_dim, seed);
        TurboQuantKVCache {
            keys: Vec::new(),
            key_corrections: Vec::new(),
            values: Vec::new(),
            rotation,
            codebook,
            head_dim,
            bits,
            seed,
        }
    }

    /// Compress and store a new (key, value) pair.
    pub fn append_kv(&mut self, k: &[f32], v: &[f32]) {
        assert_eq!(k.len(), self.head_dim);
        assert_eq!(v.len(), self.head_dim);
        // encode key and get quantized coords in rotated space
        let (qk, quantized_rotated) = encode_with_residual(k, &self.codebook, &self.rotation);

        // compute residual in rotated space
        let l2_norm = k.iter().map(|x| x * x).sum::<f32>().sqrt();
        let mut rotated_k = k.iter().map(|x| x / l2_norm).collect::<Vec<f32>>();
        self.rotation.apply(&mut rotated_k);
        let residual: Vec<f32> = rotated_k
            .iter()
            .zip(quantized_rotated.iter())
            .map(|(r, q)| r - q)
            .collect();

        let correction = encode_residual(&residual, l2_norm, self.seed);

        // encode value (no QJL needed)
        let qv = encode(v, &self.codebook, &self.rotation);

        self.keys.push(qk);
        self.key_corrections.push(correction);
        self.values.push(qv);
    }

    /// Compute attention scores Q · K_i for all stored keys.
    /// Returns a Vec of length self.len().
    pub fn attention_scores(&self, q: &[f32]) -> Vec<f32> {
        let mut rotated_q = q.to_vec();
        self.rotation.apply(&mut rotated_q);
        self.keys
            .iter()
            .zip(self.key_corrections.iter())
            .map(|(key, correction)| {
                let mse_ip = inner_product_compressed(q, key, &self.codebook, &self.rotation); // unrotated q
                corrected_inner_product(&rotated_q, mse_ip, correction) // rotated q
            })
            .collect()
    }

    /// Decode and return values at the given positions.
    pub fn get_values_decoded(&self, positions: &[usize]) -> Vec<Vec<f32>> {
        positions
            .iter()
            .map(|&i| decode(&self.values[i], &self.codebook, &self.rotation))
            .collect()
    }

    /// Total memory used by compressed keys and values, in bytes.
    pub fn memory_bytes(&self) -> usize {
        let key_bytes = self.keys.iter().map(|k| k.indices.len() + 4).sum::<usize>();
        let correction_bytes = self.key_corrections.len() * std::mem::size_of::<QJLCorrection>();
        let value_bytes = self
            .values
            .iter()
            .map(|v| v.indices.len() + 4)
            .sum::<usize>();
        key_bytes + correction_bytes + value_bytes
    }

    pub fn len(&self) -> usize {
        self.keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }
}

/// Python-facing API. PyO3 converts Vec<f32> ↔ Python list[float] automatically.
#[pymethods]
impl TurboQuantKVCache {
    #[new]
    pub fn py_new(head_dim: usize, bits: u8, seed: u64) -> Self {
        Self::new(head_dim, bits, seed)
    }

    pub fn append(&mut self, k: Vec<f32>, v: Vec<f32>) {
        self.append_kv(&k, &v);
    }

    pub fn attention_scores_py(&self, q: Vec<f32>) -> Vec<f32> {
        self.attention_scores(&q)
    }

    pub fn get_values(&self, positions: Vec<usize>) -> Vec<Vec<f32>> {
        self.get_values_decoded(&positions)
    }

    pub fn memory_bytes_py(&self) -> usize {
        self.memory_bytes()
    }

    pub fn __len__(&self) -> usize {
        self.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_vec(dim: usize, seed: usize) -> Vec<f32> {
        let v: Vec<f32> = (0..dim)
            .map(|i| (((seed + i) as f32) * 0.7).sin())
            .collect();
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.iter().map(|x| x / norm).collect()
    }

    #[test]
    fn memory_bytes_is_correct() {
        let mut cache = TurboQuantKVCache::new(128, 3, 42);
        for i in 0..1000 {
            cache.append_kv(&make_vec(128, i), &make_vec(128, i + 10000));
        }
        // Each key: 52 bytes + QJLCorrection (u128 + f32 = 20 bytes)
        // Each value: 52 bytes
        // 1000 tokens × (52 + 32 + 52) = 136_000 bytes
        let expected = 1000 * (52 + 32 + 52);
        assert_eq!(cache.memory_bytes(), expected);
    }

    #[test]
    fn attention_scores_correlate_with_true_scores() {
        let dim = 128;
        let mut cache = TurboQuantKVCache::new(dim, 3, 42);
        let n = 100;
        let keys: Vec<Vec<f32>> = (0..n).map(|i| make_vec(dim, i)).collect();

        for (i, k) in keys.iter().enumerate() {
            cache.append_kv(k, &make_vec(dim, i + 1000));
        }

        let q = make_vec(dim, 99999);
        let true_scores: Vec<f32> = keys
            .iter()
            .map(|k| q.iter().zip(k.iter()).map(|(a, b)| a * b).sum())
            .collect();
        let compressed_scores = cache.attention_scores(&q);

        // Pearson correlation > 0.98
        let corr = pearson_correlation(&true_scores, &compressed_scores);
        assert!(
            corr > 0.98,
            "attention score correlation = {corr:.4}, expected > 0.98"
        );
    }

    fn pearson_correlation(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len() as f32;
        let mean_a = a.iter().sum::<f32>() / n;
        let mean_b = b.iter().sum::<f32>() / n;
        let num: f32 = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x - mean_a) * (y - mean_b))
            .sum();
        let den_a: f32 = a.iter().map(|x| (x - mean_a).powi(2)).sum::<f32>().sqrt();
        let den_b: f32 = b.iter().map(|x| (x - mean_b).powi(2)).sum::<f32>().sqrt();
        num / (den_a * den_b)
    }
}
