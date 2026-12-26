"""
Tests for TurboQuant & RotorQuant rotations, Lloyd-Max quantization,
bit-packing, and mlx-lm KV cache integration.
"""

import unittest

import mlx.core as mx
import numpy as np

from rotorquant import RotorQuantKVCache
from rotorquant.clifford import CliffordRotation
from turboquant import TurboQuantKVCache
from turboquant.lloyd_max import LloydMaxCodebook, beta_pdf, solve_lloyd_max
from turboquant.packing import pack_indices, packed_dim, unpack_indices
from turboquant.rotation import HadamardRotation


class TestRotations(unittest.TestCase):
    def test_hadamard_roundtrip_and_norm(self):
        rng = np.random.default_rng(0)
        for dim in (32, 64, 128, 256):
            rot = HadamardRotation(dim=dim, seed=42)
            v = mx.array(rng.standard_normal((2, 4, 8, dim)).astype(np.float32))
            rotated = rot.apply(v)
            recovered = rot.apply_inverse(rotated)
            mx.eval(rotated, recovered)

            max_err = float(mx.max(mx.abs(recovered - v)).item())
            self.assertLess(
                max_err,
                1e-5,
                f"HadamardRotation roundtrip error {max_err} >= 1e-5 for dim={dim}",
            )

            orig_norm = mx.sqrt(mx.sum(v * v, axis=-1))
            rot_norm = mx.sqrt(mx.sum(rotated * rotated, axis=-1))
            norm_err = float(mx.max(mx.abs(orig_norm - rot_norm)).item())
            self.assertLess(norm_err, 1e-4, f"Norm not preserved for dim={dim}")

    def test_clifford_roundtrip_and_norm_all_dims(self):
        rng = np.random.default_rng(1)
        # Includes dim=128 (128 % 3 == 2), dim=129 (divisible by 3), dim=130 (mod 3 == 1),
        # and small dims (< 3)
        for dim in (1, 2, 3, 64, 126, 128, 129, 130, 256):
            rot = CliffordRotation(dim=dim, seed=42)
            v = mx.array(rng.standard_normal((2, 4, 8, dim)).astype(np.float32))
            rotated = rot.apply(v)
            recovered = rot.apply_inverse(rotated)
            mx.eval(rotated, recovered)

            self.assertEqual(rotated.shape, v.shape)
            self.assertEqual(recovered.shape, v.shape)

            max_err = float(mx.max(mx.abs(recovered - v)).item())
            self.assertLess(
                max_err,
                1e-5,
                f"CliffordRotation roundtrip error {max_err} >= 1e-5 for dim={dim}",
            )

            orig_norm = mx.sqrt(mx.sum(v * v, axis=-1))
            rot_norm = mx.sqrt(mx.sum(rotated * rotated, axis=-1))
            norm_err = float(mx.max(mx.abs(orig_norm - rot_norm)).item())
            self.assertLess(norm_err, 1e-4, f"Norm not preserved for dim={dim}")

            # Verify remainder coordinates are passed through identically
            if dim % 3 != 0:
                tail_err = float(
                    mx.max(mx.abs(rotated[..., rot.rotated_dim :] - v[..., rot.rotated_dim :])).item()
                )
                self.assertEqual(tail_err, 0.0)


class TestLloydMax(unittest.TestCase):
    def test_lloyd_max_3bit_mse_and_symmetry(self):
        dim = 128
        bits = 3
        centroids, boundaries = solve_lloyd_max(bits=bits, dim=dim, iters=500)

        self.assertEqual(len(centroids), 8)
        self.assertEqual(len(boundaries), 9)
        # Strictly increasing
        self.assertTrue(np.all(np.diff(centroids) > 0))
        self.assertTrue(np.all(np.diff(boundaries) > 0))
        # Symmetric around 0
        self.assertLess(np.max(np.abs(centroids + centroids[::-1])), 1e-5)

        # Analytical expected total vector MSE (d * E[(X - Q(X))^2]) for unit-norm vector
        xs = np.linspace(-1.0, 1.0, 200001)
        pdf = beta_pdf(xs, dim)
        pdf = pdf / np.trapezoid(pdf, xs)
        idx = np.clip(np.searchsorted(boundaries, xs, side="right") - 1, 0, len(centroids) - 1)
        coord_mse = float(np.trapezoid(((xs - centroids[idx]) ** 2) * pdf, xs))
        vector_mse = dim * coord_mse

        # TurboQuant paper Table 1 3-bit MSE bound is ~0.034 (total squared error on unit sphere)
        self.assertGreater(vector_mse, 0.025)
        self.assertLess(vector_mse, 0.045)

        # Empirical check on rotated random unit vectors
        rng = np.random.default_rng(7)
        vecs = rng.standard_normal((256, dim)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=-1, keepdims=True)
        rot = HadamardRotation(dim=dim, seed=123)
        cb = LloydMaxCodebook(bits=bits, dim=dim)

        v_mx = mx.array(vecs)
        q = cb.quantize(rot.apply(v_mx))
        rec = rot.apply_inverse(cb.dequantize(q))
        mx.eval(rec)
        emp_vector_mse = float(mx.mean(mx.sum((v_mx - rec) ** 2, axis=-1)).item())
        self.assertLess(emp_vector_mse, 0.05)


class TestBitPacking(unittest.TestCase):
    def test_pack_unpack_roundtrip(self):
        for bits in (2, 3, 4):
            max_val = 1 << bits
            for dim in (13, 64, 128, 130):
                x = mx.random.randint(0, max_val, shape=(1, 4, 16, dim), dtype=mx.uint8)
                p = pack_indices(x, bits)
                u = unpack_indices(p, bits, dim)
                mx.eval(x, p, u)

                self.assertEqual(p.shape, (1, 4, 16, packed_dim(dim, bits)))
                self.assertEqual(u.shape, x.shape)
                self.assertTrue(bool(mx.array_equal(x, u).item()))

    def test_3bit_128_compression_bytes(self):
        self.assertEqual(packed_dim(128, 3), 48)


class TestKVCaches(unittest.TestCase):
    def _verify_cache_protocol_and_reconstruction(self, cache_cls):
        head_dim = 128
        bits = 3
        B, H = 1, 4
        rng = np.random.default_rng(42)

        cache = cache_cls(head_dim=head_dim, bits=bits, seed=42)
        # Must NOT expose `bits` attribute (mlx_lm SDPA checks `hasattr(cache, "bits")`)
        self.assertFalse(hasattr(cache, "bits"))
        self.assertTrue(cache.empty())
        self.assertEqual(cache.offset, 0)
        self.assertEqual(cache.size(), 0)
        self.assertEqual(cache.nbytes, 0)
        self.assertEqual(cache.memory_bytes(), 0)
        self.assertTrue(cache.is_trimmable())

        # Prefill 32 tokens in float16
        k1 = mx.array(rng.standard_normal((B, H, 32, head_dim)).astype(np.float16))
        v1 = mx.array(rng.standard_normal((B, H, 32, head_dim)).astype(np.float16))
        k_out, v_out = cache.update_and_fetch(k1, v1)
        mx.eval(k_out, v_out)

        self.assertEqual(k_out.shape, (B, H, 32, head_dim))
        self.assertEqual(v_out.shape, (B, H, 32, head_dim))
        self.assertEqual(k_out.dtype, mx.float16)
        self.assertEqual(v_out.dtype, mx.float16)
        self.assertEqual(cache.offset, 32)
        self.assertEqual(cache.size(), 32)
        self.assertFalse(cache.empty())

        # Decode 4 more tokens one-by-one
        ks = [k1]
        vs = [v1]
        for _ in range(4):
            kt = mx.array(rng.standard_normal((B, H, 1, head_dim)).astype(np.float16))
            vt = mx.array(rng.standard_normal((B, H, 1, head_dim)).astype(np.float16))
            ks.append(kt)
            vs.append(vt)
            k_out, v_out = cache.update_and_fetch(kt, vt)
        mx.eval(k_out, v_out)

        self.assertEqual(cache.offset, 36)
        self.assertEqual(k_out.shape, (B, H, 36, head_dim))
        self.assertEqual(v_out.shape, (B, H, 36, head_dim))

        # Check numerical reconstruction (cosine similarity > 0.97)
        k_true = mx.concatenate(ks, axis=2).astype(mx.float32)
        v_true = mx.concatenate(vs, axis=2).astype(mx.float32)
        k_rec = k_out.astype(mx.float32)
        v_rec = v_out.astype(mx.float32)

        k_cos = mx.sum(k_true * k_rec, axis=-1) / (
            mx.sqrt(mx.sum(k_true * k_true, axis=-1))
            * mx.sqrt(mx.sum(k_rec * k_rec, axis=-1))
        )
        v_cos = mx.sum(v_true * v_rec, axis=-1) / (
            mx.sqrt(mx.sum(v_true * v_true, axis=-1))
            * mx.sqrt(mx.sum(v_rec * v_rec, axis=-1))
        )
        mx.eval(k_cos, v_cos)
        self.assertGreater(float(mx.mean(k_cos).item()), 0.97)
        self.assertGreater(float(mx.mean(v_cos).item()), 0.97)

        # Verify exact compressed byte count: 50 bytes/vec (48 packed + 2 norm) -> 5.12x vs f16
        expected_bytes = B * H * 36 * 2 * (48 + 2)
        f16_bytes = B * H * 36 * 2 * head_dim * 2
        self.assertEqual(cache.memory_bytes(), expected_bytes)
        self.assertAlmostEqual(f16_bytes / cache.memory_bytes(), 5.12, places=2)

        # Check state, make_mask, and trim
        mx.eval(cache.state)
        self.assertEqual(len(cache.state), 4)
        self.assertIsNone(cache.make_mask(1, return_array=False, window_size=None))
        self.assertEqual(cache.make_mask(8, return_array=False, window_size=None), "causal")

        trimmed = cache.trim(4)
        self.assertEqual(trimmed, 4)
        self.assertEqual(cache.offset, 32)
        k_trimmed, v_trimmed = cache.fetch()
        mx.eval(k_trimmed, v_trimmed)
        self.assertEqual(k_trimmed.shape, (B, H, 32, head_dim))

    def test_turboquant_kv_cache(self):
        self._verify_cache_protocol_and_reconstruction(TurboQuantKVCache)

    def test_rotorquant_kv_cache(self):
        self._verify_cache_protocol_and_reconstruction(RotorQuantKVCache)

    def test_mlx_lm_qwen2_end_to_end_forward(self):
        """Verify both caches work directly inside an mlx-lm Qwen2 model forward pass."""
        from mlx_lm.models.qwen2 import Model, ModelArgs

        args = ModelArgs(
            model_type="qwen2",
            hidden_size=256,
            num_hidden_layers=2,
            intermediate_size=512,
            num_attention_heads=2,
            rms_norm_eps=1e-6,
            vocab_size=1024,
            num_key_value_heads=2,
            max_position_embeddings=512,
            rope_theta=10000.0,
            tie_word_embeddings=True,
        )
        model = Model(args)
        mx.eval(model.parameters())

        prompt = mx.array([[1, 2, 3, 4, 5, 6]], dtype=mx.int32)
        next_tok = mx.array([[7]], dtype=mx.int32)

        for cache_cls in (TurboQuantKVCache, RotorQuantKVCache):
            prompt_cache = [
                cache_cls(head_dim=128, bits=3, seed=42 + i)
                for i in range(len(model.layers))
            ]
            # Prefill
            logits1 = model(prompt, cache=prompt_cache)
            mx.eval(logits1, [c.state for c in prompt_cache])
            self.assertEqual(logits1.shape, (1, 6, 1024))
            self.assertEqual(prompt_cache[0].offset, 6)

            # Decode step
            logits2 = model(next_tok, cache=prompt_cache)
            mx.eval(logits2, [c.state for c in prompt_cache])
            self.assertEqual(logits2.shape, (1, 1, 1024))
            self.assertEqual(prompt_cache[0].offset, 7)
            self.assertFalse(bool(mx.any(mx.isnan(logits2)).item()))

    def test_serve_attach_cache_factory_and_generate_step(self):
        """Verify serve.attach_cache_factory works with mlx_lm make_prompt_cache and generate_step."""
        import importlib

        from mlx_lm.models.cache import make_prompt_cache
        from mlx_lm.models.qwen2 import Model, ModelArgs

        from serve import attach_cache_factory

        generate_mod = importlib.import_module("mlx_lm.generate")

        args = ModelArgs(
            model_type="qwen2",
            hidden_size=256,
            num_hidden_layers=2,
            intermediate_size=512,
            num_attention_heads=2,
            rms_norm_eps=1e-6,
            vocab_size=1024,
            num_key_value_heads=2,
            max_position_embeddings=512,
            rope_theta=10000.0,
            tie_word_embeddings=True,
        )

        for cache_type, expected_cls in (
            ("turboquant", TurboQuantKVCache),
            ("rotorquant", RotorQuantKVCache),
        ):
            model = Model(args)
            mx.eval(model.parameters())
            n_layers = attach_cache_factory(model, cache_type, bits=3)
            self.assertEqual(n_layers, 2)

            prompt_cache = make_prompt_cache(model)
            self.assertEqual(len(prompt_cache), 2)
            self.assertTrue(all(isinstance(c, expected_cls) for c in prompt_cache))

            prompt = mx.array([1, 2, 3, 4], dtype=mx.int32)
            tokens = [
                int(tok)
                for tok, _ in generate_mod.generate_step(
                    prompt, model, max_tokens=3, prompt_cache=prompt_cache
                )
            ]
            self.assertEqual(len(tokens), 3)
            # Prompt (4) + 2 decode steps fed back into cache (last generated token isn't fed back)
            self.assertGreaterEqual(prompt_cache[0].offset, 6)


if __name__ == "__main__":
    unittest.main()
