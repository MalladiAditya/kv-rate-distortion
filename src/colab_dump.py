"""Colab-side runner: benchmark kvpress baselines and dump real (Q, K, V) tensors."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch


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


def run_kvpress_benchmark(
    model_name: str,
    ratios: list[float],
    out_json: Path,
) -> dict[str, Any]:
    """Evaluate ExpectedAttentionPress across compression ratios on retrieval vs arithmetic."""
    from transformers import pipeline
    from kvpress import ExpectedAttentionPress

    pipe = pipeline(
        "kv-press-text-generation",
        model=model_name,
        device_map="auto",
        torch_dtype="auto",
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


def dump_qkv_tensors(
    model_name: str,
    out_path: Path,
    layer_indices: list[int] | None = None,
) -> Path:
    """Run one forward pass per prompt and dump post-RoPE (Q, K, V) tensors."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        torch_dtype=torch.float16,
    )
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

    prompts = {
        "retrieval": RETRIEVAL_CONTEXT + "\nQuestion: " + RETRIEVAL_QUESTION,
        "arithmetic": ARITHMETIC_CONTEXT + "\nQuestion: " + ARITHMETIC_QUESTION,
    }

    payload: dict[str, Any] = {
        "model": model_name,
        "n_q_heads": n_q_heads,
        "n_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "layers": {},
    }

    for task_name, text in prompts.items():
        captured: dict[int, dict[str, torch.Tensor]] = {idx: {} for idx in layer_indices}
        handles = []

        for idx in layer_indices:
            attn = layers[idx].self_attn

            def make_hook(layer_id: int, proj_name: str):
                def _hook(_mod, _inp, out):
                    captured[layer_id][proj_name] = out.detach().cpu()

                return _hook

            handles.append(attn.q_proj.register_forward_hook(make_hook(idx, "q")))
            handles.append(attn.k_proj.register_forward_hook(make_hook(idx, "k")))
            handles.append(attn.v_proj.register_forward_hook(make_hook(idx, "v")))

        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        seq_len = inputs["input_ids"].shape[1]
        position_ids = torch.arange(seq_len, device=model.device).unsqueeze(0)

        try:
            with torch.no_grad():
                _ = model(**inputs, use_cache=False)
                dummy = torch.zeros(
                    (1, seq_len, head_dim),
                    device=model.device,
                    dtype=torch.float16,
                )
                cos, sin = model.model.rotary_emb(dummy, position_ids)
                cos_cpu = cos.detach().cpu()
                sin_cpu = sin.detach().cpu()
        finally:
            for h in handles:
                h.remove()

        task_layers: dict[int, dict[str, torch.Tensor]] = {}
        for idx in layer_indices:
            q = captured[idx]["q"].view(1, seq_len, n_q_heads, head_dim).transpose(1, 2)
            k = captured[idx]["k"].view(1, seq_len, n_kv_heads, head_dim).transpose(1, 2)
            v = captured[idx]["v"].view(1, seq_len, n_kv_heads, head_dim).transpose(1, 2)
            q_rot, k_rot = _apply_rope(q, k, cos_cpu, sin_cpu)

            # Expand KV heads if model uses GQA so Q, K, V align per query head.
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
