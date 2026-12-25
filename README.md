# kv-rate-distortion

**Core Question:** *In an information-theoretic sense, how many bits of an attention cache $(K, V)$ does an LLM output actually need?*

This repository bridges **Information Theory + Randomized Linear Algebra (Sketching)** with **Open-Weight LLM KV-Cache Compression** (`NVIDIA/kvpress`).

## Theory Spine
1. **Information Theory & Rate-Distortion:** David MacKay — *Information Theory, Inference, and Learning Algorithms* (Ch. 1–4, Rate-Distortion).
2. **Sketching & Subspace Embeddings:** David Woodruff — *Sketching as a Tool for Numerical Linear Algebra* ([arXiv:1411.4357](https://arxiv.org/abs/1411.4357)).
3. **Sparse + Low-Rank Recovery:** Foucart & Rauhut — *A Mathematical Introduction to Compressive Sensing*.

## Repo Layout
```text
H:\kv-rate-distortion\
├── notebooks/
│   └── 01_kvpress_dump.ipynb   # Thin Colab runner (benchmark kvpress + dump Q,K,V)
├── src/
│   ├── colab_dump.py           # Model loading, kvpress eval, Q/K/V hook dumper
│   ├── kv_native.py            # Zero-dependency ctypes bindings to Rust kernels
│   └── analyze_kv.py           # Local CPU spectral + rate-distortion (KL & Frobenius) analyzer
├── rust_core/                  # Zero-dependency Rust crate (FWHT + bit-packed KV kernels)
├── data/raw/                   # Ignored .pt dumps from Colab
└── results/                    # Generated plots and JSON metrics
```

## Quickstart

### 1. Build the Zero-Dependency Rust Kernels & Run Local Verification
```powershell
cargo test --manifest-path rust_core/Cargo.toml
cargo build --release --manifest-path rust_core/Cargo.toml
python src/analyze_kv.py --synthetic
```

### 2. Run Week 1 on Google Colab
* **Recommended:** Open `notebooks/01_kvpress_dump.ipynb` in VS Code with the official **Google Colab** (`Google.colab`) + **Jupyter** extensions, then select **Kernel -> Connect to Google Colab...**.
* **Or in Colab Web:** Upload or clone this repo and run the notebook cells.
* Download `data/raw/qkv_dump.pt` to `H:\kv-rate-distortion\data\raw\qkv_dump.pt`, then run locally:
```powershell
python src/analyze_kv.py --input data/raw/qkv_dump.pt
```
