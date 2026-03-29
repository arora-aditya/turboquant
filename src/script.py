import turboquant
cache = turboquant.TurboQuantKVCache(head_dim=128, bits=3, seed=42)
print(len(cache))  # should print 0


from mlx_lm import load
import turboquant

model, tokenizer = load("mlx-community/Qwen2.5-7B-Instruct-4bit")

print(f"Model has {len(model.layers)} layers")
print(f"First layer type: {type(model.layers[0])}")
print(f"First layer attrs: {[a for a in dir(model.layers[0]) if not a.startswith('_')]}")

# Replace each layer's KV cache
swapped = 0
for i, layer in enumerate(model.layers):
    if hasattr(layer, 'self_attn'):
        layer.self_attn.kv_cache = turboquant.TurboQuantKVCache(
            head_dim=128,
            bits=3,
            seed=42 + i
        )
        swapped += 1

print(f"Swapped {swapped} KV caches")

# Run a short generation to verify the cache works end-to-end
from mlx_lm import generate
response = generate(model, tokenizer, prompt="The capital of France is", max_tokens=10, verbose=True)