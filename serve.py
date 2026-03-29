"""
Serve Qwen2.5-7B with RotorQuant KV cache compression via mlx-lm HTTP server.
OpenAI-compatible API on http://localhost:8080

Point any client at it:
  - curl: see bottom of this file for example
  - LM Studio: add custom server at http://localhost:8080
  - Open WebUI: add OpenAI-compatible endpoint at http://localhost:8080

Usage:
    python serve.py                          # RotorQuant (default)
    python serve.py --cache turboquant
    python serve.py --cache f16             # baseline, no compression
    python serve.py --port 9090             # custom port
"""

import sys
import argparse
import types

sys.path.insert(0, ".")


def patch_model_cache(model, cache_type: str) -> int:
    if cache_type == "f16":
        return 0
    if cache_type == "rotorquant":
        from rotorquant import RotorQuantKVCache as CacheClass
    else:
        from turboquant import TurboQuantKVCache as CacheClass

    swapped = 0
    for i, layer in enumerate(model.layers):
        if hasattr(layer, "self_attn"):
            layer.self_attn.kv_cache = CacheClass(head_dim=128, bits=3, seed=42 + i)
            swapped += 1
    return swapped


def main():
    parser = argparse.ArgumentParser(description="Serve LLM with compressed KV cache")
    parser.add_argument("--cache", default="rotorquant",
                        choices=["rotorquant", "turboquant", "f16"])
    parser.add_argument("--model", default="mlx-community/Qwen2.5-7B-Instruct-4bit")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    print(f"Loading {args.model}...")
    from mlx_lm import load
    model, tokenizer = load(args.model)

    n = patch_model_cache(model, args.cache)
    print(f"KV cache : {args.cache} ({n} layers patched)")

    # Build a minimal cli_args namespace that ModelProvider expects
    from mlx_lm.server import ModelProvider, run
    import argparse as _ap

    cli_args = _ap.Namespace(
        model=args.model,
        adapter_path=None,
        draft_model=None,
        num_draft_tokens=3,
        trust_remote_code=False,
        chat_template=None,
        use_default_chat_template=False,
        temp=0.0,
        top_p=1.0,
        top_k=0,
        min_p=0.0,
        max_tokens=2048,
        chat_template_args={},
        decode_concurrency=1,
        prompt_concurrency=1,
        prefill_step_size=512,
        prompt_cache_size=0,
        prompt_cache_bytes=0,
        pipeline=False,
    )

    provider = ModelProvider(cli_args)
    # Inject our already-loaded patched model
    # Also register it under "default" so clients don't need the full model path
    provider.model = model
    provider.tokenizer = tokenizer
    provider.model_key = args.model
    provider.default_model_map["default"] = args.model
    provider.default_model_map[args.model] = args.model

    print(f"\nServing at http://{args.host}:{args.port}")
    print(f"OpenAI-compatible — connect LM Studio / Open WebUI to this address")
    print(f"\nQuick test:")
    print(f'  curl http://{args.host}:{args.port}/v1/chat/completions \\')
    print(f'    -H "Content-Type: application/json" \\')
    print(f'    -d \'{{"model": "default", "messages": [{{"role": "user", "content": "Hello!"}}]}}\'\n')

    run(host=args.host, port=args.port, model_provider=provider)


if __name__ == "__main__":
    main()
