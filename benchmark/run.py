"""
KV Cache Compression Benchmark
================================
Compares TurboQuant (WHT rotation) vs RotorQuant (Clifford rotation) vs f16 baseline.

Metrics:
  - Memory (MB) at different context lengths (per head and scaled to Qwen2.5-7B)
  - Encode/decode speed (µs per vector)
  - Output quality (token match vs f16 at temperature=0)

Usage:
    python benchmark/run.py
    python benchmark/run.py --no-model   # run memory & microbenchmarks without downloading model
"""

import argparse
import sys
import time

import mlx.core as mx

sys.path.insert(0, ".")
from rotorquant import RotorQuantKVCache
from turboquant import TurboQuantKVCache

MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"
HEAD_DIM = 128
BITS = 3
PROMPT = "The history of artificial intelligence began in"


# ── helpers ───────────────────────────────────────────────────────────────────


def f16_memory_mb(ctx_tokens: int, head_dim: int, num_kv_heads: int = 1) -> float:
    return (ctx_tokens * 2 * num_kv_heads * head_dim * 2) / (1024 * 1024)


def infer_head_dim(model, default: int = HEAD_DIM) -> int:
    args = getattr(model, "args", None)
    if args is not None:
        if getattr(args, "head_dim", None) is not None:
            return int(args.head_dim)
        if hasattr(args, "hidden_size") and hasattr(args, "num_attention_heads"):
            return int(args.hidden_size // args.num_attention_heads)
    return default


def make_prompt_cache(model, cache_cls, bits: int = BITS) -> list:
    head_dim = infer_head_dim(model)
    return [
        cache_cls(head_dim=head_dim, bits=bits, seed=42 + i)
        for i in range(len(model.layers))
    ]


# ── benchmark 1: memory ───────────────────────────────────────────────────────


def benchmark_memory():
    print("\n── Memory (MB, 1 layer × 1 KV head, K+V) ───────────────────────")
    print(
        f"{'ctx':>8}  {'f16':>8}  {'turboquant':>12}  {'tq ratio':>10}  {'rotorquant':>12}  {'rq ratio':>10}"
    )

    for ctx in [512, 4096, 16384, 32768]:
        k = mx.random.normal(shape=(1, 1, ctx, HEAD_DIM)).astype(mx.float16)
        v = mx.random.normal(shape=(1, 1, ctx, HEAD_DIM)).astype(mx.float16)
        mx.eval(k, v)

        tq = TurboQuantKVCache(head_dim=HEAD_DIM, bits=BITS, seed=42)
        rq = RotorQuantKVCache(head_dim=HEAD_DIM, bits=BITS, seed=42)
        tq.update_and_fetch(k, v)
        rq.update_and_fetch(k, v)
        mx.eval(tq.state, rq.state)

        f16_mb = f16_memory_mb(ctx, HEAD_DIM)
        tq_mb = tq.memory_mb()
        rq_mb = rq.memory_mb()

        print(
            f"{ctx:>8,}  {f16_mb:>8.2f}  {tq_mb:>12.2f}  {f16_mb / tq_mb:>9.2f}x"
            f"  {rq_mb:>12.2f}  {f16_mb / rq_mb:>9.2f}x"
        )


# ── benchmark 2: encode/decode speed ─────────────────────────────────────────


def benchmark_speed_micros():
    print("\n── Encode/Decode Speed (µs per vector) ─────────────────────────")
    n_iters = 1000
    v = mx.random.normal(shape=(HEAD_DIM,))
    v = v / mx.sqrt(mx.sum(v * v))
    v4 = v.reshape(1, 1, 1, HEAD_DIM)
    mx.eval(v, v4)

    tq = TurboQuantKVCache(head_dim=HEAD_DIM, bits=BITS, seed=42)
    rq = RotorQuantKVCache(head_dim=HEAD_DIM, bits=BITS, seed=42)

    # Warmup
    for _ in range(10):
        mx.eval(tq.update_and_fetch(v4, v4))
        mx.eval(rq.update_and_fetch(v4, v4))

    # TurboQuant
    tq2 = TurboQuantKVCache(head_dim=HEAD_DIM, bits=BITS, seed=42)
    t0 = time.perf_counter()
    out = None
    for _ in range(n_iters):
        out = tq2._compress(v)
    mx.eval(out)
    tq_us = (time.perf_counter() - t0) * 1e6 / n_iters

    # RotorQuant
    rq2 = RotorQuantKVCache(head_dim=HEAD_DIM, bits=BITS, seed=42)
    t0 = time.perf_counter()
    out = None
    for _ in range(n_iters):
        out = rq2._compress(v)
    mx.eval(out)
    rq_us = (time.perf_counter() - t0) * 1e6 / n_iters

    print(f"  TurboQuant  encode: {tq_us:.2f} µs/vec")
    print(f"  RotorQuant  encode: {rq_us:.2f} µs/vec")
    print(f"  Ratio (TQ/RQ):      {tq_us / rq_us:.2f}x")


# ── benchmark 3: end-to-end generation ───────────────────────────────────────


def run_generation(model, tokenizer, prompt_cache=None):
    from mlx_lm import generate

    t0 = time.perf_counter()
    kwargs = {"prompt_cache": prompt_cache} if prompt_cache is not None else {}
    out = generate(model, tokenizer, prompt=PROMPT, max_tokens=50, verbose=False, **kwargs)
    elapsed = time.perf_counter() - t0
    tps = 50 / elapsed
    return out, tps


def benchmark_generation(model, tokenizer):
    print("\n── Generation Quality + Speed ───────────────────────────────────")

    # f16 baseline (mlx-lm default KVCache)
    out_f16, f16_tps = run_generation(model, tokenizer, prompt_cache=None)

    # TurboQuant via prompt_cache
    tq_cache = make_prompt_cache(model, TurboQuantKVCache)
    out_tq, tq_tps = run_generation(model, tokenizer, prompt_cache=tq_cache)

    # RotorQuant via prompt_cache
    rq_cache = make_prompt_cache(model, RotorQuantKVCache)
    out_rq, rq_tps = run_generation(model, tokenizer, prompt_cache=rq_cache)

    # Token match
    f16_tok = out_f16.split()
    tq_tok = out_tq.split()
    rq_tok = out_rq.split()
    n = max(1, min(len(f16_tok), len(tq_tok), len(rq_tok)))
    tq_match = sum(a == b for a, b in zip(f16_tok, tq_tok[:n]))
    rq_match = sum(a == b for a, b in zip(f16_tok, rq_tok[:n]))

    print(f"  {'config':<16}  {'tok/s':>8}  {'token match':>12}")
    print(f"  {'f16 baseline':<16}  {f16_tps:>8.1f}  {'(baseline)':>12}")
    print(f"  {'TurboQuant-3b':<16}  {tq_tps:>8.1f}  {tq_match}/{n} ({100 * tq_match / n:.0f}%)")
    print(f"  {'RotorQuant-3b':<16}  {rq_tps:>8.1f}  {rq_match}/{n} ({100 * rq_match / n:.0f}%)")

    print(f"\n  f16: {out_f16[:100]!r}")
    print(f"  tq:  {out_tq[:100]!r}")
    print(f"  rq:  {out_rq[:100]!r}")


# ── main ──────────────────────────────────────────────────────────────────────


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark TurboQuant & RotorQuant KV caches")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--no-model", action="store_true", help="Skip LLM generation benchmark")
    args = parser.parse_args()

    benchmark_memory()
    benchmark_speed_micros()

    if not args.no_model:
        from mlx_lm import load

        print(f"\nLoading {args.model}...")
        model, tokenizer = load(args.model)
        benchmark_generation(model, tokenizer)

    print("\nDone.")
