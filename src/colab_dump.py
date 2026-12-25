"""Colab-side runner: benchmark kvpress baselines and dump real (Q, K, V) tensors."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

import torch

# Python 3.13 removed stdlib `pipes` (PEP 594), which older `fire` imports via `kvpress`.
if "pipes" not in sys.modules:
    try:
        import pipes  # noqa: F401
    except ModuleNotFoundError:
        import shlex

        sys.modules["pipes"] = shlex


RETRIEVAL_CONTEXT = (
    "System telemetry log archive.\n"
    + "Entry 001: Nominal voltage across bus A is 3.31V; temperature 41C.\n" * 60
    + "CRITICAL OVERRIDE KEY: The calibration passkey for reactor sector 7 is AMBER-9417-DELTA.\n"
    + "Entry 999: Nominal voltage across bus B is 5.02V; temperature 39C.\n" * 60
)
RETRIEVAL_QUESTION = "What is the exact calibration passkey for reactor sector 7?"

ARITHMETIC_CONTEXT = (
    "You are tracking a sequence of ledger updates starting from balance = 100.\n"
    + "".join(
        f"Step {i}: add {(i * 7) % 13 + 1}, then subtract {(i * 3) % 5 + 1}.\n"
        for i in range(1, 41)
    )
)
ARITHMETIC_QUESTION = "Compute the exact final balance after Step 40. Show only the final number."


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Split last dimension in half and rotate (-x2, x1) for RoPE."""
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to (B, H, S, D) tensors."""
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_rot = (q * cos) + (_rotate_half(q) * sin)
    k_rot = (k * cos) + (_rotate_half(k) * sin)
    return q_rot, k_rot


def _extract_kv_from_cache(cache: Any, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract (K, V) from DynamicCache (transformers 5.x) or legacy tuple cache."""
    if hasattr(cache, "layers"):
        layer_cache = cache.layers[layer_idx]
        return layer_cache.keys.detach().cpu(), layer_cache.values.detach().cpu()
    if hasattr(cache, "key_cache"):
        return cache.key_cache[layer_idx].detach().cpu(), cache.value_cache[layer_idx].detach().cpu()
    return cache[layer_idx][0].detach().cpu(), cache[layer_idx][1].detach().cpu()


def run_kvpress_benchmark(
    model_name: str,
    ratios: list[float],
    out_json: Path,
) -> dict[str, Any]:
    """Evaluate ExpectedAttentionPress across compression ratios on retrieval vs arithmetic."""
    # Python 3.13 removed stdlib `pipes` (PEP 594), which older `fire` imports for `pipes.quote`.
    if "pipes" not in sys.modules:
        try:
            import pipes  # noqa: F401
        except ModuleNotFoundError:
            import shlex

            sys.modules["pipes"] = shlex

    from transformers import pipeline
    from kvpress import ExpectedAttentionPress

    pipe = pipeline(
        "kv-press-text-generation",
        model=model_name,
        device_map="auto",
        dtype="auto",
    )

    tasks = {
        "retrieval": (RETRIEVAL_CONTEXT, RETRIEVAL_QUESTION, "AMBER-9417-DELTA"),
        "arithmetic": (ARITHMETIC_CONTEXT, ARITHMETIC_QUESTION, None),
    }

    report: dict[str, Any] = {"model": model_name, "runs": []}
    for task_name, (context, question, expected) in tasks.items():
        for ratio in ratios:
            press = ExpectedAttentionPress(compression_ratio=ratio) if ratio > 0 else None
            result = pipe(context, question=question, press=press)
            answer = result["answer"].strip()
            entry = {
                "task": task_name,
                "compression_ratio": ratio,
                "answer": answer,
                "expected_substring": expected,
                "exact_hit": (expected in answer) if expected else None,
            }
            report["runs"].append(entry)
            print(f"[{task_name} | ratio={ratio:.2f}] -> {answer[:120]}")

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def capture_qkv_for_prompts(
    model: Any,
    encode_fn: Callable[[str], dict[str, torch.Tensor]],
    prompts: dict[str, str],
    model_name: str = "unknown",
    layer_indices: list[int] | None = None,
) -> dict[str, Any]:
    """Run forward passes with use_cache=True and return post-norm, post-RoPE (Q, K, V) tensors."""
    model.eval()
    layers = model.model.layers
    n_layers = len(layers)
    if layer_indices is None:
        layer_indices = sorted({0, n_layers // 2, n_layers - 1})

    n_q_heads = model.config.num_attention_heads
    n_kv_heads = getattr(model.config, "num_key_value_heads", n_q_heads)
    head_dim = getattr(
        model.config, "head_dim", model.config.hidden_size // n_q_heads
    )

    payload: dict[str, Any] = {
        "model": model_name,
        "n_q_heads": n_q_heads,
        "n_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "layers": {},
    }

    for task_name, text in prompts.items():
        captured_q: dict[int, torch.Tensor] = {}
        captured_rope: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        handles = []

        for idx in layer_indices:
            attn = layers[idx].self_attn

            def make_pre_hook(layer_id: int):
                def _pre_hook(_mod, _args, kwargs):
                    pos_emb = kwargs.get("position_embeddings")
                    if pos_emb is not None:
                        captured_rope[layer_id] = (
                            pos_emb[0].detach().cpu(),
                            pos_emb[1].detach().cpu(),
                        )

                return _pre_hook

            def make_q_hook(layer_id: int, attn_mod: Any):
                def _q_hook(_mod, _inp, out):
                    bsz, slen, _ = out.shape
                    q = out.view(bsz, slen, -1, head_dim)
                    # Qwen3 applies RMSNorm on Q per-head before RoPE.
                    if hasattr(attn_mod, "q_norm"):
                        q = attn_mod.q_norm(q)
                    captured_q[layer_id] = q.transpose(1, 2).detach().cpu()

                return _q_hook

            handles.append(attn.register_forward_pre_hook(make_pre_hook(idx), with_kwargs=True))
            handles.append(attn.q_proj.register_forward_hook(make_q_hook(idx, attn)))

        inputs = {k: v.to(model.device) for k, v in encode_fn(text).items()}
        seq_len = inputs["input_ids"].shape[1]

        try:
            with torch.no_grad():
                outputs = model(**inputs, use_cache=True)
        finally:
            for h in handles:
                h.remove()

        task_layers: dict[int, dict[str, torch.Tensor]] = {}
        for idx in layer_indices:
            q = captured_q[idx]
            if idx in captured_rope:
                cos, sin = captured_rope[idx]
            else:
                position_ids = torch.arange(seq_len, device=model.device).unsqueeze(0)
                dummy = torch.zeros((1, seq_len, head_dim), device=model.device, dtype=q.dtype)
                cos, sin = model.model.rotary_emb(dummy, position_ids)
                cos, sin = cos.detach().cpu(), sin.detach().cpu()

            k_rot, v = _extract_kv_from_cache(outputs.past_key_values, idx)
            q_rot, _ = _apply_rope(q, q[..., :head_dim], cos, sin)

            repeat = n_q_heads // n_kv_heads
            if repeat > 1:
                k_rot = k_rot.repeat_interleave(repeat, dim=1)
                v = v.repeat_interleave(repeat, dim=1)

            task_layers[idx] = {
                "q": q_rot.squeeze(0).to(torch.float16),
                "k": k_rot.squeeze(0).to(torch.float16),
                "v": v.squeeze(0).to(torch.float16),
            }
        payload["layers"][task_name] = task_layers
        print(f"Captured {task_name}: seq_len={seq_len}, layers={layer_indices}")

    return payload


def dump_qkv_tensors(
    model_name: str,
    out_path: Path,
    layer_indices: list[int] | None = None,
) -> Path:
    """Load model/tokenizer and save post-RoPE (Q, K, V) tensors to disk."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        dtype="auto",
    )

    prompts = {
        "retrieval": RETRIEVAL_CONTEXT + "\nQuestion: " + RETRIEVAL_QUESTION,
        "arithmetic": ARITHMETIC_CONTEXT + "\nQuestion: " + ARITHMETIC_QUESTION,
    }
    payload = capture_qkv_for_prompts(
        model=model,
        encode_fn=lambda text: tokenizer(text, return_tensors="pt"),
        prompts=prompts,
        model_name=model_name,
        layer_indices=layer_indices,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    print(f"Saved Q/K/V dump to {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab kvpress benchmark + QKV dumper")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--ratios", type=float, nargs="+", default=[0.0, 0.5, 0.75])
    parser.add_argument("--out-json", type=Path, default=Path("results/week1_kvpress_eval.json"))
    parser.add_argument("--out-pt", type=Path, default=Path("data/raw/qkv_dump.pt"))
    parser.add_argument("--skip-bench", action="store_true")
    args = parser.parse_args()

    if not args.skip_bench:
        run_kvpress_benchmark(args.model, args.ratios, args.out_json)
    dump_qkv_tensors(args.model, args.out_pt)


if __name__ == "__main__":
    main()
