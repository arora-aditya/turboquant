# TurboQuant

KV cache compression for transformer inference on Apple Silicon.

**Stack:** Python · MLX · mlx-lm · Qwen2.5-7B
**Hardware:** Apple M2 Mac mini (8–16 GB unified memory)

---

## What This Is

Standard transformer inference keeps every past key and value vector in memory — the KV cache. At long context lengths this dominates memory usage. On an M2 with 8–16 GB unified memory, running Qwen2.5-7B in 4-bit weights (~4 GB) at 32K context adds another ~7 GB of f16 KV cache, which causes OOM.

This repo implements two compression schemes that reduce KV cache memory ~5× with negligible quality loss, making 32K+ context viable on consumer hardware.

---

## Implementations

### `turboquant/` — TurboQuant (WHT rotation + Lloyd-Max)

The reference implementation. Two-stage pipeline:

1. **Rotation:** Apply a randomized Walsh-Hadamard Transform (WHT) to each KV vector. After rotation, every coordinate independently follows a known Beta distribution — regardless of the original data. This lets us use a single universal codebook for all models and layers.

2. **Quantization:** Apply Lloyd-Max scalar quantization tuned for the Beta distribution. At 3-bit, this gives 8 centroids computed offline and embedded as constants. No per-block normalization needed — zero overhead.

WHT is O(d log d) and in-place. The sign-flip mask is deterministic from a seed — never stored in full.

### `rotorquant/` — RotorQuant (Clifford rotor rotation + Lloyd-Max)

An experimental variant that replaces WHT with rotations from the Clifford algebra Cl(3,0). Instead of transforming all d dimensions at once (O(d log d)), it groups dimensions into triples and applies a rotor sandwich product R x R̃ to each group (~100 FMAs total, independent of d).

Same Lloyd-Max quantization as TurboQuant. Different rotation geometry — rotors are SO(3) elements acting on 3D subspaces, rather than the full O(d) Walsh-Hadamard construction.

Both implementations share the same KV cache interface and are drop-in replacements for each other.

---

## Repository Layout

```
turboquant/
├── turboquant/            # TurboQuant — WHT rotation
│   ├── __init__.py
│   ├── rotation.py        # Walsh-Hadamard Transform + sign mask (MLX)
│   ├── lloyd_max.py       # Beta distribution codebook solver (NumPy → MLX)
│   ├── kv_cache.py        # TurboQuantKVCache — drop-in for mlx-lm
│   └── DESIGN.md          # Original implementation design doc
├── rotorquant/            # RotorQuant — Clifford rotation
│   ├── __init__.py
│   ├── clifford.py        # Cl(3,0) rotor operations (MLX)
│   └── kv_cache.py        # RotorQuantKVCache — same interface
├── turboquant-rust/       # Archived Rust prototype (PyO3 + WHT)
│   └── src/               # rotation.rs, lloyd_max.rs, quantizer.rs, qjl.rs, kv_cache.rs
├── benchmark/
│   └── run.py             # Memory, speed, and output quality benchmarks
└── serve.py               # OpenAI-compatible server (mlx-lm + cache swap)
```

---

## Usage

### Inference server

```bash
python serve.py                      # RotorQuant (default)
python serve.py --cache turboquant   # TurboQuant
python serve.py --cache f16          # baseline, no compression
python serve.py --port 9090          # custom port
```

Serves an OpenAI-compatible API at `http://localhost:8080`. Point LM Studio, Open WebUI, or curl at it directly.

### Programmatic use

```python
from turboquant import TurboQuantKVCache
# or: from rotorquant import RotorQuantKVCache

cache = TurboQuantKVCache(head_dim=128, bits=3, seed=42)
cache.update(keys, values)   # keys/values: [batch, heads, seq, dim]
k, v = cache.fetch()         # returns decompressed tensors for attention
```

### Swapping into mlx-lm

```python
from mlx_lm import load
from turboquant import TurboQuantKVCache

model, tokenizer = load("mlx-community/Qwen2.5-7B-Instruct-4bit")
for i, layer in enumerate(model.layers):
    if hasattr(layer, "self_attn"):
        layer.self_attn.kv_cache = TurboQuantKVCache(head_dim=128, bits=3, seed=42 + i)
```

### Benchmarks

```bash
python benchmark/run.py
```

Measures memory (MB), encode/decode speed (µs/vector), and output token match vs f16 baseline at 512, 4K, 16K, and 32K context lengths.

---

## Memory Savings

At 3-bit with 128-dim heads:

| Context | f16 KV Cache | TurboQuant 3-bit | Ratio |
|---------|-------------|------------------|-------|
| 512     | ~110 MB     | ~22 MB           | ~5×   |
| 4K      | ~875 MB     | ~175 MB          | ~5×   |
| 16K     | ~3.5 GB     | ~700 MB          | ~5×   |
| 32K     | ~7 GB       | ~1.4 GB          | ~5×   |

The 32K row is the point — f16 runs OOM on 8–16 GB unified memory.

---

## Algorithm Notes

**Why rotate first?** Without rotation, scalar quantization requires per-block statistics (mean, variance) that add 1–2 bits of overhead per block. After WHT rotation, every coordinate follows the same known Beta distribution regardless of the input, so one universal codebook works everywhere — no per-block constants.

**Why Lloyd-Max?** Lloyd-Max finds the codebook that minimizes MSE for a given distribution. Since we know the distribution exactly (Beta marginal after WHT), we can solve the optimal codebook offline and embed it as constants. At 3-bit with d=128, expected MSE ≈ 0.034.

**WHT vs Clifford rotors:** WHT is theoretically clean and well-studied in the literature. Clifford rotors are a geometric alternative — each rotor acts on a 3D subspace with fixed ~100 FMA cost independent of d, potentially faster on hardware where the butterfly loop structure of WHT is less cache-friendly.

**QJL (not yet active):** The original TurboQuant paper includes a 1-bit residual correction (QJL) that removes bias from inner product estimates. Community experience suggests it doesn't meaningfully improve perplexity at 3-bit. The Rust prototype in `turboquant-rust/` has the implementation; it's not wired into the Python version yet.

---

## Background

This is a learning project working through KV cache compression from first principles. The `turboquant-rust/` directory contains an earlier Rust prototype that was archived when we switched to pure MLX Python for faster iteration with mlx-lm integration. The design doc at `turboquant/DESIGN.md` has detailed notes on the original implementation plan.
