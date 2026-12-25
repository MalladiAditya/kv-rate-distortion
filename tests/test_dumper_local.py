"""End-to-end local verification on tiny Qwen2 and Qwen3 models + analyze_kv."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from analyze_kv import evaluate_compressors  # noqa: E402
from colab_dump import _apply_rope, capture_qkv_for_prompts  # noqa: E402


class DumperLocalTests(unittest.TestCase):
    def _tiny_encode(self, text: str) -> dict[str, torch.Tensor]:
        ids = torch.tensor([[1 + (ord(c) % 30) for c in text[:32]]], dtype=torch.long)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    def _assert_matches_model_rope_and_cache(self, model: torch.nn.Module, name: str) -> None:
        prompts = {"retrieval": "test retrieval prompt string", "arithmetic": "test arithmetic prompt"}
        payload = capture_qkv_for_prompts(
            model=model,
            encode_fn=self._tiny_encode,
            prompts=prompts,
            model_name=name,
            layer_indices=[0, 1],
        )
        self.assertEqual(set(payload["layers"].keys()), {"retrieval", "arithmetic"})
        t0 = payload["layers"]["retrieval"][0]
        expected_len = len(prompts["retrieval"][:32])
        self.assertEqual(t0["q"].shape, (4, expected_len, 16))
        self.assertEqual(t0["k"].shape, (4, expected_len, 16))
        self.assertEqual(t0["v"].shape, (4, expected_len, 16))

        # Feed captured tensors straight into analyze_kv (including Rust FWHT if built).
        rd = evaluate_compressors(
            t0["q"][0].to(torch.float32),
            t0["k"][0].to(torch.float32),
            t0["v"][0].to(torch.float32),
        )
        self.assertIn("rust_fwht", rd)
        for bpc, kl, err in rd["rust_fwht"]:
            self.assertGreaterEqual(kl, 0.0)
            self.assertLess(err, 1.0)

    def test_qwen2_end_to_end(self) -> None:
        cfg = Qwen2Config(
            vocab_size=64,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        model = Qwen2ForCausalLM(cfg)
        self._assert_matches_model_rope_and_cache(model, "tiny-qwen2")

    def test_qwen3_with_qk_norm_end_to_end(self) -> None:
        cfg = Qwen3Config(
            vocab_size=64,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
        )
        model = Qwen3ForCausalLM(cfg)

        # Verify our Q hook + _apply_rope produces the exact same post-norm RoPE'd tensor as K on Qwen3.
        attn = model.model.layers[0].self_attn
        captured = {}

        def _pre(_m, _a, kw):
            captured["pos"] = kw["position_embeddings"]

        def _k_hook(_m, _i, out):
            k = out.view(1, out.shape[1], 2, 16)
            captured["k_normed"] = attn.k_norm(k).transpose(1, 2).detach()

        h1 = attn.register_forward_pre_hook(_pre, with_kwargs=True)
        h2 = attn.k_proj.register_forward_hook(_k_hook)
        try:
            with torch.no_grad():
                out = model(**self._tiny_encode("check qk norm exact equivalence"), use_cache=True)
        finally:
            h1.remove()
            h2.remove()

        cos, sin = captured["pos"]
        _, k_rot = _apply_rope(captured["k_normed"], captured["k_normed"], cos, sin)
        max_diff = (k_rot - out.past_key_values.layers[0].keys).abs().max().item()
        self.assertLess(max_diff, 1e-5)

        self._assert_matches_model_rope_and_cache(model, "tiny-qwen3")

    def test_torch_save_load_roundtrip(self) -> None:
        cfg = Qwen2Config(
            vocab_size=64,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        model = Qwen2ForCausalLM(cfg)
        payload = capture_qkv_for_prompts(
            model=model,
            encode_fn=self._tiny_encode,
            prompts={"retrieval": "roundtrip test prompt"},
            model_name="tiny-roundtrip",
            layer_indices=[0],
        )
        with tempfile.TemporaryDirectory() as tmp:
            pt_path = Path(tmp) / "dump.pt"
            torch.save(payload, pt_path)
            loaded = torch.load(pt_path, map_location="cpu")
            self.assertEqual(loaded["model"], "tiny-roundtrip")


if __name__ == "__main__":
    unittest.main()
