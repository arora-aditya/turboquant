"""
KV Cache Compression Benchmark
================================
Compares TurboQuant (WHT rotation) vs RotorQuant (Clifford rotation) vs f16 baseline.

Metrics:
  - Memory (MB) at different context lengths
  - Encode/decode speed (µs per vector)
  - Output quality (token match vs f16 at temperature=0)

Usage:
    python benchmark/run.py
"""

import sys
import time
import numpy as np
import mlx.core as mx
from mlx_lm import load, generate

sys.path.insert(0, ".")
from turboquant import TurboQuantKVCache
from rotorquant import RotorQuantKVCache

MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"
HEAD_DIM = 128
BITS = 3
PROMPT = "The history of artificial intelligence began in"


# ── helpers ───────────────────────────────────────────────────────────────────

def f16_memory_mb(ctx_tokens: int, head_dim: int) -> float:
    return (ctx_tokens * 2 * head_dim * 2) / (1024 * 1024)


# ── benchmark 1: memory ───────────────────────────────────────────────────────

def benchmark_memory():
    print("\n── Memory (MB) ──────────────────────────────────────────────────")
    print(f"{'ctx':>8}  {'f16':>8}  {'turboquant':>12}  {'tq ratio':>10}  {'rotorquant':>12}  {'rq ratio':>10}")

    for ctx in [512, 4096, 16384, 32768]:
        dummy = [0.01] * HEAD_DIM

        tq = TurboQuantKVCache(head_dim=HEAD_DIM, bits=BITS, seed=42)
        rq = RotorQuantKVCache(head_dim=HEAD_DIM, bits=BITS, seed=42)
        for _ in range(ctx):
            k = mx.array([dummy])
            v = mx.array([dummy])
            k4 = k.reshape(1, 1, 1, HEAD_DIM)
            v4 = v.reshape(1, 1, 1, HEAD_DIM)
            tq.update(k4, v4)
            rq.update(k4, v4)

        f16_mb  = f16_memory_mb(ctx, HEAD_DIM)
        tq_mb   = tq.memory_mb()
        rq_mb   = rq.memory_mb()

        print(f"{ctx:>8,}  {f16_mb:>8.2f}  {tq_mb:>12.2f}  {f16_mb/tq_mb:>9.2f}x  {rq_mb:>12.2f}  {f16_mb/rq_mb:>9.2f}x")


# ── benchmark 2: encode/decode speed ─────────────────────────────────────────

def benchmark_speed_micros():
    print("\n── Encode/Decode Speed (µs per vector) ─────────────────────────")
    n_iters = 1000
    v = mx.random.normal(shape=(HEAD_DIM,))
    v = v / mx.sqrt(mx.sum(v * v))
    v4 = v.reshape(1, 1, 1, HEAD_DIM)

    tq = TurboQuantKVCache(head_dim=HEAD_DIM, bits=BITS, seed=42)
    rq = RotorQuantKVCache(head_dim=HEAD_DIM, bits=BITS, seed=42)

    # Warmup
    for _ in range(10):
        tq.update(v4, v4)
        rq.update(v4, v4)

    # TurboQuant
    tq2 = TurboQuantKVCache(head_dim=HEAD_DIM, bits=BITS, seed=42)
    t0 = time.perf_counter()
    for _ in range(n_iters):
        tq2._compress(v)
    mx.eval(tq2._compress(v))
    tq_us = (time.perf_counter() - t0) * 1e6 / n_iters

    # RotorQuant
    rq2 = RotorQuantKVCache(head_dim=HEAD_DIM, bits=BITS, seed=42)
    t0 = time.perf_counter()
    for _ in range(n_iters):
        rq2._compress(v)
    mx.eval(rq2._compress(v))
    rq_us = (time.perf_counter() - t0) * 1e6 / n_iters

    print(f"  TurboQuant  encode: {tq_us:.2f} µs/vec")
    print(f"  RotorQuant  encode: {rq_us:.2f} µs/vec")
    print(f"  Speedup: {tq_us/rq_us:.2f}x")


# ── benchmark 3: end-to-end generation ───────────────────────────────────────

def install_cache(model, cache_cls):
    for i, layer in enumerate(model.layers):
        if hasattr(layer, 'self_attn'):
            layer.self_attn.kv_cache = cache_cls(
                head_dim=HEAD_DIM, bits=BITS, seed=42 + i
            )


def reset_cache(model):
    for layer in model.layers:
        if hasattr(layer, 'self_attn') and hasattr(layer.self_attn, 'kv_cache'):
            del layer.self_attn.kv_cache


def run_generation(model, tokenizer, label):
    t0 = time.time()
    out = generate(model, tokenizer, prompt=PROMPT, max_tokens=50, verbose=False)
    elapsed = time.time() - t0
    tps = 50 / elapsed
    return out, tps


def benchmark_generation(model, tokenizer):
    print("\n── Generation Quality + Speed ───────────────────────────────────")

    # f16 baseline
    reset_cache(model)
    out_f16, f16_tps = run_generation(model, tokenizer, "f16")

    # TurboQuant
    install_cache(model, TurboQuantKVCache)
    out_tq, tq_tps = run_generation(model, tokenizer, "TurboQuant")
    reset_cache(model)

    # RotorQuant
    install_cache(model, RotorQuantKVCache)
    out_rq, rq_tps = run_generation(model, tokenizer, "RotorQuant")
    reset_cache(model)

    # Token match
    f16_tok = out_f16.split()
    tq_tok  = out_tq.split()
    rq_tok  = out_rq.split()
    n = min(len(f16_tok), len(tq_tok), len(rq_tok))
    tq_match = sum(a == b for a, b in zip(f16_tok, tq_tok[:n]))
    rq_match = sum(a == b for a, b in zip(f16_tok, rq_tok[:n]))

    print(f"  {'config':<16}  {'tok/s':>8}  {'token match':>12}")
    print(f"  {'f16 baseline':<16}  {f16_tps:>8.1f}  {'(baseline)':>12}")
    print(f"  {'TurboQuant-3b':<16}  {tq_tps:>8.1f}  {tq_match}/{n} ({100*tq_match/n:.0f}%)")
    print(f"  {'RotorQuant-3b':<16}  {rq_tps:>8.1f}  {rq_match}/{n} ({100*rq_match/n:.0f}%)")

    print(f"\n  f16: {out_f16[:100]!r}")
    print(f"  tq:  {out_tq[:100]!r}")
    print(f"  rq:  {out_rq[:100]!r}")


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"Loading {MODEL}...")
    model, tokenizer = load(MODEL)

    benchmark_memory()
    benchmark_speed_micros()
    benchmark_generation(model, tokenizer)

    print("\nDone.")
