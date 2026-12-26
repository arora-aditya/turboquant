# TurboQuant

From-scratch KV cache quantization (**TurboQuant** & Clifford **RotorQuant**) for Apple Silicon LLM inference with [MLX](https://github.com/ml-explore/mlx) and [mlx-lm](https://github.com/ml-explore/mlx-lm).

**Stack:** Python · MLX · mlx-lm · Rust (archived prototype)
**Hardware:** Apple Silicon (M-series unified memory)

---

## Overview

During autoregressive transformer inference, the KV cache grows linearly with context length and often becomes the memory bottleneck on 8–16 GB Apple Silicon machines.

This repository implements two drop-in, `mlx-lm`-compatible KV cache compressors using **3-bit bit-packed storage** (50 bytes per 128-dim vector vs 256 bytes in `f16` — **5.12× compression**):

1. **`turboquant/` — TurboQuant (Walsh-Hadamard Transform + Lloyd-Max):**
   - Applies a deterministic randomized Walsh-Hadamard Transform (WHT, $O(d \log d)$) to each unit-normalized KV vector so coordinates follow a known Beta marginal distribution.
   - Quantizes each rotated coordinate with an offline Lloyd-Max codebook (8 centroids at 3-bit, expected unit-sphere squared error $\approx 0.034$) — no per-block scales/zeros needed.
   - Bit-packs indices into contiguous `uint8` buffers (48 bytes for $d=128$ at 3-bit) plus a 2-byte `float16` L2 norm.

2. **`rotorquant/` — RotorQuant (Clifford Cl(3,0) Rotors + Lloyd-Max):**
   - Replaces WHT with block-diagonal $\mathrm{SO}(3)$ rotations constructed from Clifford algebra $\mathrm{Cl}(3,0)$ rotors acting on 3D coordinate triples ($R x \tilde{R}$).
   - Trailing $d \bmod 3$ coordinates (e.g., 2 coordinates for $d=128$) pass through as identity, keeping the transform strictly orthogonal and invertible for any `head_dim`.
   - Shares the same Lloyd-Max codebook, bit-packing, and `mlx-lm` cache interface as `TurboQuantKVCache`.

---

## Repository Layout

```text
turboquant/
├── turboquant/            # TurboQuant — WHT rotation + Lloyd-Max + bit-packing (MLX)
│   ├── __init__.py
│   ├── rotation.py        # Randomized Walsh-Hadamard Transform
│   ├── lloyd_max.py       # Beta distribution Lloyd-Max codebook solver
│   ├── packing.py         # Vectorized 2/3/4-bit MLX bit-packing
│   ├── kv_cache.py        # TurboQuantKVCache (mlx-lm KVCache interface)
│   └── DESIGN.md          # Original design notes
├── rotorquant/            # RotorQuant — Cl(3,0) Clifford rotor rotation (MLX)
│   ├── __init__.py
│   ├── clifford.py        # Cl(3,0) rotor operations (strictly orthogonal for any dim)
│   └── kv_cache.py        # RotorQuantKVCache (same mlx-lm interface)
├── turboquant-rust/       # Archived Rust + PyO3 prototype (WHT + Lloyd-Max + QJL)
│   └── src/               # rotation.rs, lloyd_max.rs, quantizer.rs, qjl.rs, kv_cache.rs
├── tests/
│   └── test_quantization.py
├── benchmark/
│   └── run.py             # Memory, microbenchmark, and end-to-end generation benchmarks
├── serve.py               # OpenAI-compatible mlx-lm server with compressed KV cache
├── pyproject.toml
└── LICENSE
```

---

## Installation

Requires macOS on Apple Silicon and Python 3.10+.

```bash
git clone https://github.com/arora-aditya/turboquant.git
cd turboquant
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

---

## Usage

### With `mlx-lm` (`prompt_cache`)

Both `TurboQuantKVCache` and `RotorQuantKVCache` implement the `mlx-lm` cache interface (`update_and_fetch`, `offset`, `state`, `is_trimmable`, `trim`, `make_mask`, `nbytes`) and pass directly into `generate(..., prompt_cache=...)`:

```python
from mlx_lm import generate, load
from turboquant import TurboQuantKVCache
# or: from rotorquant import RotorQuantKVCache

model, tokenizer = load("mlx-community/Qwen2.5-7B-Instruct-4bit")
head_dim = model.args.hidden_size // model.args.num_attention_heads

prompt_cache = [
    TurboQuantKVCache(head_dim=head_dim, bits=3, seed=42 + i)
    for i in range(len(model.layers))
]

output = generate(
    model,
    tokenizer,
    prompt="Explain how KV cache quantization works:",
    max_tokens=128,
    prompt_cache=prompt_cache,
)
print(output)
```

### OpenAI-Compatible Inference Server

```bash
python serve.py                      # RotorQuant 3-bit (default)
python serve.py --cache turboquant   # TurboQuant 3-bit
python serve.py --cache f16          # Uncompressed baseline
python serve.py --port 9090          # Custom port
```

Serves an OpenAI-compatible API at `http://127.0.0.1:8080`.

> **Security note:** `serve.py` does not implement authentication. Keep the default `--host 127.0.0.1` for local use and do **not** expose `--host 0.0.0.0` on untrusted networks.

### Benchmarks & Tests

```bash
# Run Python unit & mlx-lm integration tests
python -m unittest discover -s tests -v
# (or: pytest)

# Run Rust prototype unit tests
cd turboquant-rust && cargo test

# Run memory & encode microbenchmarks (no model download required)
python benchmark/run.py --no-model

# Run full benchmark including Qwen2.5-7B generation
python benchmark/run.py
```

---

## Verified Memory Compression

For `head_dim = 128` at **3-bit** bit-packed storage:

- **f16 baseline:** `128 × 2 bytes = 256 bytes / vector`
- **MLX 3-bit packed (`TurboQuantKVCache` / `RotorQuantKVCache`):** `48 bytes (packed indices) + 2 bytes (f16 norm) = 50 bytes / vector` (**5.12× compression**)
- **Rust prototype (`turboquant-rust/`):**
  - Values (packed + 4-byte aligned f16 norm): `52 bytes / vector` (**4.92×**)
  - Keys with 1-bit QJL correction (`52 B + 32 B QJLCorrection`): `84 bytes / vector` (**3.05×**; combined K+V `136 B` vs `512 B` = **3.76×**)

Measured active cache memory (`cache.memory_mb()`) from `benchmark/run.py --no-model` and scaled totals:

| Context | 1 Layer × 1 Head (f16 → 3-bit) | Qwen2.5-7B (28L × 4 KV heads: f16 → 3-bit) | Llama-3-8B (32L × 8 KV heads: f16 → 3-bit) | Ratio |
|--------:|-------------------------------:|-------------------------------------------:|-------------------------------------------:|------:|
| 512     | 0.25 MB → 0.05 MB              | 28.0 MB → 5.47 MB                          | 64.0 MB → 12.5 MB                          | 5.12× |
| 4,096   | 2.00 MB → 0.39 MB              | 224.0 MB → 43.75 MB                        | 512.0 MB → 100.0 MB                        | 5.12× |
| 16,384  | 8.00 MB → 1.56 MB              | 896.0 MB → 175.0 MB                        | 2.00 GB → 400.0 MB                         | 5.12× |
| 32,768  | 16.00 MB → 3.12 MB             | 1.75 GB → 350.0 MB                         | 4.00 GB → 781.3 MB                         | 5.12× |

---

## References

- **TurboQuant:** Zandieh et al., *TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate* (2025), [arXiv:2504.19874](https://arxiv.org/abs/2504.19874)
- **PolarQuant:** Han et al., *PolarQuant: Quantizing KV Caches with Polar Transformation* (2025), [arXiv:2502.02617](https://arxiv.org/abs/2502.02617)
- **QJL:** Zandieh et al., *QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead* (2024), [arXiv:2406.03482](https://arxiv.org/abs/2406.03482)

---

## License

MIT — see [LICENSE](LICENSE).
