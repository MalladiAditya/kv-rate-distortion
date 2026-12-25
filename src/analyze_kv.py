"""Local CPU analyzer: spectral decay, sketching, and rate-distortion curves on (Q, K, V)."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


def _causal_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact causal attention distribution P and output O = P @ V."""
    seq_len, head_dim = q.shape
    logits = (q @ k.T) / math.sqrt(head_dim)
    mask = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool), diagonal=1)
    logits = logits.masked_fill(mask, float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    out = probs @ v
    return probs, out


def _mean_kl_bits(p_true: torch.Tensor, p_approx: torch.Tensor) -> float:
    """Average row-wise KL(P_true || P_approx) in bits."""
    eps = 1e-12
    p_a = p_approx.clamp(min=eps)
    kl_nats = torch.where(
        p_true > eps,
        p_true * (torch.log(p_true.clamp(min=eps)) - torch.log(p_a)),
        torch.zeros_like(p_true),
    ).sum(dim=-1)
    return float((kl_nats.mean() / math.log(2.0)).item())


def _spectral_stats(mat: torch.Tensor) -> dict[str, object]:
    """Compute singular values, normalized energy, and Shannon effective rank."""
    s = torch.linalg.svdvals(mat)
    energy = s.pow(2)
    probs = energy / (energy.sum() + 1e-12)
    entropy = -torch.where(
        probs > 1e-12, probs * torch.log(probs.clamp(min=1e-12)), torch.zeros_like(probs)
    ).sum()
    eff_rank = float(torch.exp(entropy).item())
    cum_energy = torch.cumsum(probs, dim=0)
    rank_95 = int((cum_energy < 0.95).sum().item() + 1)
    return {
        "singular_values": s.numpy(),
        "effective_rank": eff_rank,
        "rank_95": min(rank_95, len(s)),
        "full_rank": len(s),
    }


def _quantize_rows(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Symmetric per-row uniform scalar quantization to b bits."""
    qmax = (1 << (bits - 1)) - 1 if bits > 1 else 1
    row_max = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    if bits == 1:
        signs = torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))
        scale = x.abs().mean(dim=-1, keepdim=True)
        return signs * scale
    scale = row_max / qmax
    q_int = torch.round(x / scale).clamp(-qmax, qmax)
    return q_int * scale


def evaluate_compressors(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, seed: int = 42
) -> dict[str, list[tuple[float, float, float]]]:
    """Return (bits_per_coord, kl_bits, rel_out_err) across four compression methods."""
    rng = torch.Generator().manual_seed(seed)
    seq_len, head_dim = q.shape
    p_true, o_true = _causal_attention(q, k, v)
    o_norm = float(torch.linalg.norm(o_true).item()) + 1e-12

    results: dict[str, list[tuple[float, float, float]]] = {
        "svd_oracle": [],
        "jl_sketch": [],
        "naive_quant": [],
        "rot_quant": [],
    }

    # 1. Truncated SVD on K (Eckart-Young oracle)
    u_k, s_k, vh_k = torch.linalg.svd(k, full_matrices=False)
    for r in [max(1, head_dim // 16), max(2, head_dim // 8), head_dim // 4, head_dim // 2]:
        k_hat = (u_k[:, :r] * s_k[:r]) @ vh_k[:r, :]
        p_hat, o_hat = _causal_attention(q, k_hat, v)
        bpc = 16.0 * r * (seq_len + head_dim) / (seq_len * head_dim)
        kl = _mean_kl_bits(p_true, p_hat)
        err = float(torch.linalg.norm(o_true - o_hat).item()) / o_norm
        results["svd_oracle"].append((bpc, kl, err))

    # 2. Johnson-Lindenstrauss random subspace projection on (Q, K)
    for m in [max(2, head_dim // 8), head_dim // 4, head_dim // 2, (3 * head_dim) // 4]:
        proj = torch.randn((head_dim, m), generator=rng) / math.sqrt(m)
        q_sk = q @ proj
        k_sk = k @ proj
        # Scale logits by sqrt(head_dim) rather than sqrt(m) because proj preserves inner products.
        logits = (q_sk @ k_sk.T) / math.sqrt(head_dim)
        mask = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool), diagonal=1)
        p_hat = torch.softmax(logits.masked_fill(mask, float("-inf")), dim=-1)
        o_hat = p_hat @ v
        bpc = 16.0 * m / head_dim
        kl = _mean_kl_bits(p_true, p_hat)
        err = float(torch.linalg.norm(o_true - o_hat).item()) / o_norm
        results["jl_sketch"].append((bpc, kl, err))

    # 3 & 4. Uniform quantization vs Orthogonal-rotated quantization (1, 2, 3, 4, 8 bits)
    g = torch.randn((head_dim, head_dim), generator=rng)
    orth, _ = torch.linalg.qr(g)
    q_rot = q @ orth
    k_rot = k @ orth

    for bits in [1, 2, 3, 4, 8]:
        bpc = bits + 16.0 / head_dim  # b bits/coord + 1 FP16 scale per row

        k_naive = _quantize_rows(k, bits)
        p_naive, o_naive = _causal_attention(q, k_naive, v)
        results["naive_quant"].append(
            (bpc, _mean_kl_bits(p_true, p_naive), float(torch.linalg.norm(o_true - o_naive).item()) / o_norm)
        )

        k_rot_q = _quantize_rows(k_rot, bits)
        p_rot, o_rot = _causal_attention(q_rot, k_rot_q, v)
        results["rot_quant"].append(
            (bpc, _mean_kl_bits(p_true, p_rot), float(torch.linalg.norm(o_true - o_rot).item()) / o_norm)
        )

    # 5. Native Rust O(d log d) Rademacher-FWHT + bit-packed 2-bit / 4-bit kernels
    try:
        import kv_native  # sibling module when run as `python src/analyze_kv.py`

        q_fwht = kv_native.rademacher_fwht(q.numpy(), seed=seed)
        k_fwht = kv_native.rademacher_fwht(k.numpy(), seed=seed)
        mask = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool), diagonal=1)
        rust_pts = []
        for bits in (2, 4):
            packed_k, scales_k = kv_native.pack_rows(k_fwht, bits)
            logits_np = kv_native.packed_logits(q_fwht, packed_k, scales_k, bits)
            p_rust = torch.softmax(torch.from_numpy(logits_np).masked_fill(mask, float("-inf")), dim=-1)
            o_rust = p_rust @ v
            bpc = bits + 16.0 / head_dim
            rust_pts.append(
                (bpc, _mean_kl_bits(p_true, p_rust), float(torch.linalg.norm(o_true - o_rust).item()) / o_norm)
            )
        results["rust_fwht"] = rust_pts
    except (ImportError, FileNotFoundError):
        pass

    return results


def make_synthetic_qkv(seq_len: int = 256, head_dim: int = 64, seed: int = 7) -> dict:
    """Build realistic synthetic Q/K/V with outlier channels and decaying spectrum."""
    rng = torch.Generator().manual_seed(seed)
    decay = torch.exp(-torch.arange(head_dim, dtype=torch.float32) / 10.0)
    q = torch.randn((seq_len, head_dim), generator=rng) * decay
    k = torch.randn((seq_len, head_dim), generator=rng) * decay
    # Inject massive channel outliers (characteristic of real Transformer Keys).
    k[:, 0] *= 8.0
    k[:, 3] *= 5.0
    v = torch.randn((seq_len, head_dim), generator=rng) * decay
    return {
        "model": "synthetic-gqa-test",
        "layers": {"synthetic": {0: {"q": q.unsqueeze(0), "k": k.unsqueeze(0), "v": v.unsqueeze(0)}}},
    }


def plot_analysis(
    k_mat: torch.Tensor,
    rd_results: dict[str, list[tuple[float, float, float]]],
    out_dir: Path,
    tag: str,
) -> None:
    """Save singular-value spectrum and rate-distortion plots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = _spectral_stats(k_mat)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    sv = np.asarray(spec["singular_values"])
    axes[0].semilogy(np.arange(1, len(sv) + 1), sv / (sv[0] + 1e-12), marker="o", markersize=3)
    axes[0].set_title(
        f"Key Spectrum ({tag})\neff_rank={spec['effective_rank']:.1f}, rank_95={spec['rank_95']}/{spec['full_rank']}"
    )
    axes[0].set_xlabel("Singular Value Index")
    axes[0].set_ylabel("Normalized Singular Value")
    axes[0].grid(True, alpha=0.3)

    for label, pts in rd_results.items():
        pts_sorted = sorted(pts, key=lambda t: t[0])
        xs = [p[0] for p in pts_sorted]
        ys = [max(p[1], 1e-7) for p in pts_sorted]
        axes[1].semilogy(xs, ys, marker="o", label=label)

    axes[1].set_title(f"Rate-Distortion on Attention Softmax ({tag})")
    axes[1].set_xlabel("Bits per Key Coordinate (FP16 baseline = 16)")
    axes[1].set_ylabel("Mean Attention KL (bits)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plot_path = out_dir / f"rate_distortion_{tag}.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"Saved plot: {plot_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Q/K/V spectra and rate-distortion")
    parser.add_argument("--input", type=Path, default=Path("data/raw/qkv_dump.pt"))
    parser.add_argument("--synthetic", action="store_true", help="Run on synthetic outlier QKV")
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--head", type=int, default=0)
    args = parser.parse_args()

    payload = make_synthetic_qkv() if args.synthetic else torch.load(args.input, map_location="cpu")
    print(f"Loaded model payload: {payload.get('model', 'unknown')}")

    for task_name, task_layers in payload["layers"].items():
        for layer_idx, tensors in task_layers.items():
            q = tensors["q"][args.head].to(torch.float32)
            k = tensors["k"][args.head].to(torch.float32)
            v = tensors["v"][args.head].to(torch.float32)
            tag = f"{task_name}_L{layer_idx}_H{args.head}"
            rd = evaluate_compressors(q, k, v)
            spec = _spectral_stats(k)
            print(
                f"\n=== {tag} (S={k.shape[0]}, d={k.shape[1]}, "
                f"eff_rank={spec['effective_rank']:.1f}, rank_95={spec['rank_95']}) ==="
            )
            for method, pts in rd.items():
                summary = ", ".join(f"{b:.2f}b->KL={kl:.4f}" for b, kl, _ in pts)
                print(f"  {method:12s}: {summary}")
            plot_analysis(k, rd, args.out_dir, tag)


if __name__ == "__main__":
    main()
