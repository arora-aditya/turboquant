"""
Serve LLMs with TurboQuant or RotorQuant KV cache compression via mlx-lm HTTP server.
OpenAI-compatible API on http://127.0.0.1:8080 by default.

Security note: This server has no authentication. Keep the default `--host 127.0.0.1`
and do not expose `--host 0.0.0.0` on untrusted networks.

Usage:
    python serve.py                          # RotorQuant (default)
    python serve.py --cache turboquant
    python serve.py --cache f16              # baseline, no compression
    python serve.py --port 9090              # custom port
"""

import argparse
import sys

sys.path.insert(0, ".")


def infer_head_dim(model, default: int = 128) -> int:
    """Infer attention head_dim from an mlx-lm model."""
    args = getattr(model, "args", None)
    if args is not None:
        if getattr(args, "head_dim", None) is not None:
            return int(args.head_dim)
        if hasattr(args, "hidden_size") and hasattr(args, "num_attention_heads"):
            return int(args.hidden_size // args.num_attention_heads)
    if hasattr(model, "layers") and len(model.layers) > 0:
        attn = getattr(model.layers[0], "self_attn", None)
        if attn is not None:
            if hasattr(attn, "head_dim"):
                return int(attn.head_dim)
            if hasattr(attn, "scale"):
                return int(round(1.0 / (attn.scale ** 2)))
    return default


def make_prompt_cache_list(model, cache_type: str, bits: int = 3) -> list:
    """Construct a per-layer list of compressed KV caches for `prompt_cache`."""
    if cache_type == "rotorquant":
        from rotorquant import RotorQuantKVCache as CacheClass
    elif cache_type == "turboquant":
        from turboquant import TurboQuantKVCache as CacheClass
    else:
        raise ValueError(f"Unsupported compressed cache_type: {cache_type}")

    head_dim = infer_head_dim(model)
    return [
        CacheClass(head_dim=head_dim, bits=bits, seed=42 + i)
        for i in range(len(model.layers))
    ]


def attach_cache_factory(model, cache_type: str, bits: int = 3) -> int:
    """
    Attach a `make_cache` factory on `model` so `mlx_lm.models.cache.make_prompt_cache`
    (used by `mlx_lm.server` and `generate_step`) creates compressed KV caches
    and passes them via `prompt_cache` on every request.
    """
    if cache_type == "f16":
        return 0

    model.make_cache = lambda: make_prompt_cache_list(model, cache_type, bits=bits)
    return len(model.layers)


def main():
    parser = argparse.ArgumentParser(description="Serve LLM with compressed KV cache")
    parser.add_argument(
        "--cache",
        default="rotorquant",
        choices=["rotorquant", "turboquant", "f16"],
    )
    parser.add_argument("--bits", type=int, default=3, choices=[2, 3, 4])
    parser.add_argument("--model", default="mlx-community/Qwen2.5-7B-Instruct-4bit")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.server import ModelProvider, run

    class CompressedCacheModelProvider(ModelProvider):
        def __init__(self, cli_args, cache_type: str, bits: int):
            self.cache_type = cache_type
            self.cache_bits = bits
            self.patched_layers = 0
            super().__init__(cli_args)

        def load(self, model_path, adapter_path=None, draft_model_path=None):
            model, tokenizer = super().load(model_path, adapter_path, draft_model_path)
            if self.cache_type != "f16" and model is not None:
                self.patched_layers = attach_cache_factory(
                    model, self.cache_type, bits=self.cache_bits
                )
                # Recompute batchability against our custom cache factory
                self.is_batchable = (
                    self.draft_model is None
                    and all(hasattr(c, "merge") for c in make_prompt_cache(model))
                )
            return model, tokenizer

    cli_args = argparse.Namespace(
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

    print(f"Loading {args.model}...")
    provider = CompressedCacheModelProvider(cli_args, args.cache, args.bits)
    provider.default_model_map["default"] = "default_model"
    print(f"KV cache : {args.cache} ({provider.patched_layers} layers configured)")

    print(f"\nServing at http://{args.host}:{args.port}")
    print("OpenAI-compatible — connect LM Studio / Open WebUI to this address")
    print("\nQuick test:")
    print(f"  curl http://{args.host}:{args.port}/v1/chat/completions \\")
    print('    -H "Content-Type: application/json" \\')
    print(
        '    -d \'{"model": "default", "messages": [{"role": "user", "content": "Hello!"}]}\'\n'
    )

    run(host=args.host, port=args.port, model_provider=provider)


if __name__ == "__main__":
    main()
