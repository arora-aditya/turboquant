"""
TurboQuant Benchmark
====================
Measures three things vs f16 baseline:
  1. KV cache memory at different context lengths
  2. Decode speed (tokens/sec)
  3. Output quality (greedy decode comparison at temperature=0)

Usage:
    python benchmark/run.py
"""

import time
import turboquant
from mlx_lm import load, generate

MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"
HEAD_DIM = 128
BITS = 3

# ── helpers ──────────────────────────────────────────────────────────────────

def install_turboquant_cache(model):
    """Swap every layer's KV cache with TurboQuantKVCache."""
    swapped = 0
    for i, layer in enumerate(model.layers):
        if hasattr(layer, 'self_attn'):
            layer.self_attn.kv_cache = turboquant.TurboQuantKVCache(
                head_dim=HEAD_DIM,
                bits=BITS,
                seed=42 + i,
            )
            swapped += 1
    return swapped


def reset_cache(model):
    """Remove our cache so mlx-lm uses its default f16 cache on next run."""
    for layer in model.layers:
        if hasattr(layer, 'self_attn'):
            if hasattr(layer.self_attn, 'kv_cache'):
                del layer.self_attn.kv_cache


# ── benchmark 1: memory ───────────────────────────────────────────────────────

def benchmark_memory():
    print("\n── Memory Benchmark ─────────────────────────────────────────────")
    print(f"{'context':>10}  {'turboquant_mb':>15}  {'f16_mb':>10}  {'ratio':>8}")

    for ctx_tokens in [512, 4096, 16384]:
        # TurboQuant memory: fill a cache with ctx_tokens KV pairs
        cache = turboquant.TurboQuantKVCache(head_dim=HEAD_DIM, bits=BITS, seed=42)
        dummy_vec = [0.01] * HEAD_DIM
        for _ in range(ctx_tokens):
            cache.append(dummy_vec, dummy_vec)

        tq_bytes = cache.memory_bytes_py()
        tq_mb = tq_bytes / (1024 * 1024)

        # f16 memory: each KV pair = 2 vectors × 128 dims × 2 bytes (f16) = 512 bytes
        f16_bytes = ctx_tokens * 2 * HEAD_DIM * 2
        f16_mb = f16_bytes / (1024 * 1024)

        ratio = f16_bytes / tq_bytes

        print(f"{ctx_tokens:>10,}  {tq_mb:>15.2f}  {f16_mb:>10.2f}  {ratio:>8.2f}x")


# ── benchmark 2: speed at increasing context lengths ─────────────────────────

# A ~4K token prompt built by repeating a passage
_BASE = (
    "The transformer architecture revolutionized natural language processing. "
    "Attention mechanisms allow models to weigh the importance of different tokens. "
    "Self-attention computes queries, keys, and values from the same input sequence. "
    "Positional encodings help the model understand token order. "
)

def make_prompt(target_tokens, tokenizer):
    """Repeat _BASE until we hit roughly target_tokens tokens."""
    text = _BASE
    while len(tokenizer.encode(text)) < target_tokens:
        text += _BASE
    # trim to exactly target_tokens
    ids = tokenizer.encode(text)[:target_tokens]
    return tokenizer.decode(ids)


def run_speed(model, tokenizer, prompt, label, use_turboquant):
    if use_turboquant:
        install_turboquant_cache(model)
    else:
        reset_cache(model)

    max_tokens = 50
    t0 = time.time()
    out = generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, verbose=False)
    elapsed = time.time() - t0
    tps = max_tokens / elapsed
    return tps, out


def benchmark_speed(model, tokenizer):
    print("\n── Speed + Memory at Context Length ─────────────────────────────")
    print(f"{'config':<20}  {'ctx':>6}  {'tok/s':>8}  {'kv_mb':>8}")

    for ctx in [512, 4096, 16384]:
        prompt = make_prompt(ctx, tokenizer)

        # f16 baseline
        f16_tps, out_f16 = run_speed(model, tokenizer, prompt, "f16", use_turboquant=False)

        # TurboQuant
        tq_tps, out_tq = run_speed(model, tokenizer, prompt, "tq", use_turboquant=True)

        # Memory at this context
        cache = turboquant.TurboQuantKVCache(head_dim=HEAD_DIM, bits=BITS, seed=42)
        dummy = [0.01] * HEAD_DIM
        for _ in range(ctx):
            cache.append(dummy, dummy)
        tq_mb = cache.memory_bytes_py() / (1024 * 1024)
        f16_mb = (ctx * 2 * HEAD_DIM * 2) / (1024 * 1024)

        print(f"{'f16 baseline':<20}  {ctx:>6,}  {f16_tps:>8.1f}  {f16_mb:>8.2f}")
        print(f"{'turboquant-3b':<20}  {ctx:>6,}  {tq_tps:>8.1f}  {tq_mb:>8.2f}")
        print()

    reset_cache(model)
    return out_f16, out_tq


# ── benchmark 3: output quality ───────────────────────────────────────────────

def benchmark_quality(model, tokenizer, out_f16, out_tq):
    print("\n── Output Quality ───────────────────────────────────────────────")
    print(f"  f16 output:  {out_f16[:120]!r}")
    print(f"  tq  output:  {out_tq[:120]!r}")

    # Token-level match
    f16_tokens = out_f16.split()
    tq_tokens  = out_tq.split()
    n = min(len(f16_tokens), len(tq_tokens))
    matches = sum(a == b for a, b in zip(f16_tokens, tq_tokens))
    print(f"  Token match: {matches}/{n} ({100*matches/n:.1f}%)")


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"Loading {MODEL}...")
    model, tokenizer = load(MODEL)

    benchmark_memory()
    out_f16, out_tq = benchmark_speed(model, tokenizer)
    benchmark_quality(model, tokenizer, out_f16, out_tq)

    print("\nDone.")
