# TurboQuant: From-Scratch Implementation Design Doc

**Stack:** Rust (nightly) · PyO3 FFI · mlx-lm · Qwen2.5-7B  
**Hardware:** Apple M2 Mac mini (8–16 GB unified memory)  
**Target:** `aarch64-apple-darwin`

---

## 1. What We're Building and Why

TurboQuant compresses the KV cache in transformer inference to 3 bits per coordinate with zero accuracy loss. This is not weight quantization — the model weights stay as-is. We're compressing the runtime memory that grows with context length.

On an M2 with 8–16 GB unified memory, Qwen2.5-7B in 4-bit weights takes ~4 GB. At 32K context, the f16 KV cache adds another ~7 GB. TurboQuant compresses that cache to ~1.4 GB, making long-context inference viable.

| Context | f16 KV Cache | TurboQuant 3-bit | Savings |
|---------|-------------|------------------|---------|
| 4K      | ~875 MB     | ~175 MB          | 5×      |
| 16K     | ~3.5 GB     | ~700 MB          | 5×      |
| 32K     | ~7 GB       | ~1.4 GB          | 5×      |

---

## 2. Algorithm Overview

TurboQuant has two stages. Understanding why each exists is critical before implementing either.

### Stage 1 — PolarQuant (MSE quantization)

**Problem:** Standard scalar quantization on KV vectors is inefficient because vector coordinates have unknown, model-dependent distributions. Every quantizer needs to store per-block normalization constants, which add 1–2 bits of overhead and eat into compression gains.

**Solution:** Apply a random rotation to the vector first. After rotation, every coordinate independently follows a known Beta distribution regardless of the original data. This means:
- You can solve the optimal scalar quantizer (Lloyd-Max) once, offline, for the Beta distribution
- No per-block constants needed at runtime — zero overhead
- The codebook is universal: same codebook works for every model, every layer

**The rotation:** Use a randomized Walsh-Hadamard Transform (WHT) with a deterministic sign-flip mask. WHT is O(n log n), in-place, no memory allocation. The sign mask is derived from a seed — never stored in full.

**Lloyd-Max quantization:** After rotation, each coordinate is scalar-quantized using precomputed centroids. For 3-bit, you have 8 centroids. The centroids are solved offline by minimizing MSE for the Beta distribution and embedded as compile-time constants.

**Bit packing:** For a 128-dim head vector at 3-bit, the packed output is 48 bytes of packed indices + 4 bytes f16 norm = 52 bytes total, vs 256 bytes in f16. That's your 4.9× compression.

### Stage 2 — QJL (inner product bias correction)

**Problem:** MSE-optimal quantization (Stage 1) is biased for inner product estimation. Attention scores are computed as `softmax(QK^T / sqrt(d))` — if `K` is quantized with MSE quantization, the dot products `Q · K_compressed` are systematically off. Errors compound across all tokens.

**Solution:** After Stage 1, compute the residual `r = x - x_quantized`. Project `r` into a random 1-bit sign vector. This single bit per coordinate corrects the bias in inner product estimates with variance O(1/d). For d=128, that's very tight.

**Practical note:** Several community implementers (llama.cpp discussion #20969) independently found that dropping QJL and allocating all bits to Lloyd-Max centroids gives identical perplexity at 3-bit. QJL matters most at 1–2 bit widths. We implement it correctly, but the benchmark will tell us if it's worth the overhead on M2.

---

## 3. Repository Structure

```
turboquant/
├── Cargo.toml
├── build.rs                  # Solve Lloyd-Max codebooks at compile time
├── src/
│   ├── lib.rs                # Public API + PyO3 exports
│   ├── rotation.rs           # Walsh-Hadamard Transform + sign mask
│   ├── lloyd_max.rs          # Beta distribution + codebook solver
│   ├── quantizer.rs          # Encode/decode + 3-bit packing
│   ├── qjl.rs                # 1-bit residual correction
│   └── kv_cache.rs           # TurboQuantKVCache struct
├── benches/
│   └── throughput.rs         # Criterion: encode/decode throughput
├── tests/
│   └── paper_bounds.rs       # Validate MSE against paper's Table 1
├── ffi/
│   └── mlx_bridge.py         # PyO3 shim + mlx-lm KV cache swap
└── benchmark/
    └── run.py                # End-to-end benchmark vs f16 baseline
```

---

## 4. File-by-File Specification

### 4.1 `rotation.rs`

**Purpose:** Apply a randomized Walsh-Hadamard Transform to a vector in-place.

**Interface:**
```rust
pub struct HadamardRotation {
    dim: usize,
    sign_mask: Vec<u64>,  // bitfield, derived from seed
}

impl HadamardRotation {
    pub fn new(dim: usize, seed: u64) -> Self
    pub fn apply(&self, v: &mut [f32])      // forward rotation
    pub fn apply_inverse(&self, v: &mut [f32])  // inverse (same op, WHT is self-inverse up to scale)
}
```

**Implementation notes:**
- WHT requires `dim` to be a power of 2. Qwen2.5-7B has 128-dim heads — perfect.
- The standard WHT butterfly loop: for each stride s = 1, 2, 4, ..., dim/2, iterate pairs (i, i+s) and do `(a+b, a-b)`.
- After WHT, multiply each coordinate by its sign from `sign_mask`. Signs are deterministic from seed using a simple LCG or splitmix64 — no RNG state needed at decode time.
- Normalize by `1/sqrt(dim)` to preserve vector norm.
- **Validate:** Apply rotation, then inverse rotation. Should recover original vector within float32 epsilon.

**Why WHT not a random Gaussian matrix:** A full d×d Gaussian rotation matrix would be O(d²) to apply. WHT is O(d log d) and the sign-flip approximates a Gaussian rotation statistically — proven sufficient for the Beta distribution concentration argument in the paper.

---

### 4.2 `lloyd_max.rs`

**Purpose:** Solve and store the optimal scalar quantizer for the Beta distribution that arises after rotation.

**The math:** After rotating a unit-norm vector in d dimensions with WHT, each coordinate follows a Beta distribution. Specifically, the marginal distribution of any coordinate x is:

```
f(x) = Γ(d/2) / (√π · Γ((d-1)/2)) · (1 - x²)^((d-3)/2),  x ∈ [-1, 1]
```

For d=128, this is very concentrated around 0 — nearly Gaussian. The Lloyd-Max algorithm finds the optimal k centroids and k+1 boundary points that minimize expected MSE under this distribution.

**Interface:**
```rust
pub struct LloydMaxCodebook {
    pub bits: u8,
    pub centroids: Vec<f32>,    // 2^bits values, sorted
    pub boundaries: Vec<f32>,   // 2^bits + 1 boundary points
}

impl LloydMaxCodebook {
    pub fn solve(bits: u8, dim: usize, iters: usize) -> Self
    pub fn quantize_scalar(&self, x: f32) -> u8   // returns index
    pub fn dequantize_scalar(&self, idx: u8) -> f32
}
```

**Implementation notes:**
- Solve via iterative Lloyd-Max: initialize centroids uniformly, then alternate between (1) assign each point to nearest centroid and (2) move centroid to conditional mean of its region.
- Use numerical integration over the Beta PDF to compute conditional means — no sampling needed.
- Run until convergence (change in centroids < 1e-7) or 500 iterations.
- **This runs in `build.rs` at compile time.** Output is a Rust source file with `const CODEBOOK_3BIT: [f32; 8] = [...]` embedded directly. Zero runtime cost.
- Validate: codebook MSE should match paper's Table 1 within 1%. At 3-bit: MSE ≈ 0.034.

**Codebooks to generate:** 2-bit (4 centroids), 3-bit (8 centroids), 4-bit (16 centroids). We'll primarily use 3-bit.

---

### 4.3 `quantizer.rs`

**Purpose:** Encode a full KV vector (post-rotation) and decode it back. Handle bit packing.

**Interface:**
```rust
pub struct QuantizedVector {
    pub norm: f16,           // L2 norm of original vector (4 bytes)
    pub indices: Vec<u8>,    // packed bit indices (48 bytes for 128-dim at 3-bit)
}

pub fn encode(v: &[f32], codebook: &LloydMaxCodebook, rotation: &HadamardRotation) -> QuantizedVector
pub fn decode(qv: &QuantizedVector, codebook: &LloydMaxCodebook, rotation: &HadamardRotation) -> Vec<f32>
pub fn inner_product_compressed(q: &[f32], k: &QuantizedVector, codebook: &LloydMaxCodebook, rotation: &HadamardRotation) -> f32
```

**Bit packing for 3-bit at dim=128:**
- 128 indices × 3 bits = 384 bits = 48 bytes
- Pack 8 indices into 3 bytes (8 × 3 = 24 bits = 3 bytes exactly)
- Use little-endian bit order for simplicity
- Final layout: 4 bytes (f16 norm, zero-padded) + 48 bytes packed = 52 bytes per vector

**Encode steps:**
1. Store L2 norm of v
2. Normalize v to unit sphere
3. Apply rotation (WHT + sign flip)
4. For each coordinate: binary search boundaries → store centroid index
5. Pack indices into bytes

**Decode steps:**
1. Unpack indices from bytes
2. Look up centroid values
3. Apply inverse rotation
4. Multiply by stored norm

**The asymmetric attention trick:** For attention score computation `Q · K`, we don't need to fully decode K. Keep Q in f32, decode K's indices to centroids, apply inverse rotation, dot product. This is faster than decoding to full f32 first.

---

### 4.4 `qjl.rs`

**Purpose:** 1-bit residual correction to make inner product estimates unbiased.

**Interface:**
```rust
pub struct QJLCorrection {
    pub sign_bits: u128,   // 1 bit per dimension, fits in u128 for dim=128
    pub scale: f32,        // theoretical correction factor = sqrt(π/2) · norm / sqrt(d)
}

pub fn encode_residual(residual: &[f32], seed: u64) -> QJLCorrection
pub fn corrected_inner_product(q: &[f32], k_mse: f32, k_qjl: &QJLCorrection) -> f32
```

**Implementation notes:**
- Residual = original vector − MSE-quantized vector (post-rotation, pre-inverse-rotation)
- Project residual onto a random ±1 vector (same seed as sign mask, different offset)
- Store just the sign of each projection as a single bit
- Correction term: `scale · (q_rotated · sign_bits_as_±1)`
- Final estimate: `k_mse_inner_product + correction_term`
- **If benchmarks show QJL adds latency without improving perplexity at 3-bit, it can be disabled via a feature flag.**

---

### 4.5 `kv_cache.rs`

**Purpose:** A KV cache struct that stores compressed keys and values, with an interface matching what mlx-lm expects.

**Interface:**
```rust
pub struct TurboQuantKVCache {
    keys: Vec<QuantizedVector>,    // one per token per layer
    values: Vec<QuantizedVector>,  // values use MSE-only (no QJL needed — not in inner product path)
    rotation: HadamardRotation,
    codebook: LloydMaxCodebook,
    head_dim: usize,
    bits: u8,
}

impl TurboQuantKVCache {
    pub fn new(head_dim: usize, bits: u8, seed: u64) -> Self
    pub fn append_kv(&mut self, k: &[f32], v: &[f32])
    pub fn get_keys_compressed(&self) -> &[QuantizedVector]
    pub fn get_values_decoded(&self, positions: &[usize]) -> Vec<Vec<f32>>
    pub fn memory_bytes(&self) -> usize
    pub fn len(&self) -> usize
}
```

**Notes:**
- Keys are compressed with QJL (they participate in Q·K attention scores)
- Values are compressed MSE-only (they're used in weighted sum V·softmax_weights — MSE quantization is fine here)
- `memory_bytes()` is used by the benchmark to report actual compression ratio

---

### 4.6 `ffi/mlx_bridge.py`

**Purpose:** PyO3 shim that exposes the Rust library to Python and swaps the KV cache in mlx-lm.

**The swap pattern:**
```python
import turboquant  # compiled .dylib via PyO3
from mlx_lm import load

model, tokenizer = load("mlx-community/Qwen2.5-7B-Instruct-4bit")

# Replace each layer's KV cache with TurboQuant version
cache = model.make_cache()
for i, layer in enumerate(model.layers):
    if hasattr(layer, 'self_attn'):
        cache[i] = turboquant.TurboQuantKVCache(
            head_dim=layer.self_attn.head_dim,  # 128 for Qwen2.5-7B
            bits=3,
            seed=42 + i  # per-layer seed for independent rotations
        )

# Inference runs normally — cache is transparent to mlx-lm
```

**PyO3 exports needed from Rust:**
```rust
#[pyclass]
pub struct TurboQuantKVCache { ... }

#[pymethods]
impl TurboQuantKVCache {
    #[new]
    fn new(head_dim: usize, bits: u8, seed: u64) -> Self
    fn append(&mut self, k: Vec<f32>, v: Vec<f32>)
    fn attention_scores(&self, q: Vec<f32>) -> Vec<f32>
    fn get_values(&self, positions: Vec<usize>) -> Vec<Vec<f32>>
    fn memory_bytes(&self) -> usize
}
```

---

### 4.7 `benchmark/run.py`

**Purpose:** Measure the three numbers that matter.

**Benchmark matrix:**

| Metric | How |
|--------|-----|
| KV cache memory (MB) | `cache.memory_bytes()` at each context length |
| Tokens/sec (decode) | Wall-clock time for 100 generated tokens |
| Perplexity | WikiText-2 test set, stride=512 |

**Context lengths to test:** 4K, 16K, 32K tokens

**Baseline:** Same model, same prompts, f16 KV cache (mlx-lm default)

**Output format:**
```
config          ctx     kv_mb   tok/s   ppl
f16 baseline    4K      875     42.3    6.19
turboquant-3b   4K      175     44.1    6.21
f16 baseline    16K     3500    38.1    6.19
turboquant-3b   16K     700     41.8    6.22
f16 baseline    32K     OOM     —       —
turboquant-3b   32K     1400    39.2    6.24
```

The OOM row is the whole point.

---

## 5. Build and Test Sequence

Work through files in this order. Each step has a validation gate before proceeding.

### Step 1: Environment
```bash
rustup install nightly
rustup default nightly
rustup target add aarch64-apple-darwin
cargo new turboquant --lib
cd turboquant
```

Add to `Cargo.toml`:
```toml
[lib]
crate-type = ["cdylib", "rlib"]

[dependencies]
pyo3 = { version = "0.21", features = ["extension-module"] }
half = "2.3"

[build-dependencies]
# for build.rs codebook generation
```

### Step 2: `rotation.rs`
**Gate:** `cargo test rotation` — apply WHT, then inverse WHT, recover original vector within 1e-5.

### Step 3: `lloyd_max.rs` + `build.rs`
**Gate:** Codebook MSE at 3-bit ≈ 0.034 (paper Table 1, within 1%). Print codebook centroids and verify they're symmetric around 0.

### Step 4: `quantizer.rs`
**Gate:** Encode a random unit vector, decode it, verify MSE matches codebook MSE. Verify `QuantizedVector` is exactly 52 bytes for dim=128 at 3-bit.

### Step 5: `qjl.rs`
**Gate:** Generate 1000 random vector pairs, compute true inner products and corrected estimates. Verify mean bias < 0.001 and variance matches O(1/d) bound.

### Step 6: `kv_cache.rs`
**Gate:** Fill cache with 1000 random KV pairs, verify `memory_bytes()` ≈ 1000 × 52 × 2 bytes (keys + values). Verify attention scores over compressed keys have correlation > 0.98 with true scores.

### Step 7: PyO3 bindings
```bash
pip install maturin
maturin develop --release
python -c "import turboquant; print(turboquant.__version__)"
```

### Step 8: mlx-lm integration
**Gate:** Run a 512-token generation with TurboQuant cache, compare output tokens to f16 baseline at temperature=0. Should be identical or near-identical.

### Step 9: Full benchmark
```bash
python benchmark/run.py --model mlx-community/Qwen2.5-7B-Instruct-4bit
```

---

## 6. Key Implementation Traps

**WHT normalization:** After WHT, divide by `sqrt(dim)`. Easy to forget, causes the Beta distribution argument to break — your centroids will be wrong.

**Sign mask symmetry:** The sign flip must be applied before quantization AND inverted after dequantization. If you apply it in the wrong order on decode, inner products will be silently wrong (not obviously wrong — just slightly off).

**QJL residual:** The residual is computed in the rotated space, not the original space. Compute `rotated_original - quantized_rotated`, not `original - dequantized_original`.

**Values don't need QJL:** Only keys participate in the `Q·K` inner product. Values are weighted-summed using the attention weights, which are already computed. Compressing values with MSE-only is correct and saves the QJL overhead for half the cache.

**Per-layer seeds:** Each transformer layer should use a different rotation seed. Using the same rotation for all layers means a coordinate that's hard to quantize in layer 0 is hard in every layer — correlated errors. Independent seeds break this correlation.

**f16 norm storage:** Store the pre-normalization L2 norm as f16, not f32. Saves 2 bytes per vector with negligible precision loss (norms are O(sqrt(d)) ≈ 11 for d=128, well within f16 range).

---

## 7. Expected Results

Based on the paper and community implementations (llama.cpp discussion #20969, tonbistudio/turboquant-pytorch):

- **MSE at 3-bit:** ~0.034 (matching paper Table 1)
- **Compression ratio:** 4.9× vs f16 for 128-dim heads
- **Perplexity delta:** < 0.05 over f16 baseline
- **Attention score correlation:** > 0.98 at 3-bit
- **Decode speed:** Neutral to slightly faster (smaller memory footprint → better cache utilization)
- **32K context:** Should work without OOM on 16 GB M2; marginal on 8 GB depending on model

The honest unknown is whether QJL earns its keep at 3-bit on this hardware. The benchmark will tell us.
