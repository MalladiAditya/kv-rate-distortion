"""Zero-dependency ctypes bindings to the Rust kv_core library."""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import numpy as np


def _find_library() -> Path:
    root = Path(__file__).resolve().parent.parent / "rust_core" / "target" / "release"
    if sys.platform == "win32":
        candidates = [root / "kv_core.dll", root / "libkv_core.dll"]
    elif sys.platform == "darwin":
        candidates = [root / "libkv_core.dylib"]
    else:
        candidates = [root / "libkv_core.so"]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Compiled Rust library not found in {root}. Run: cargo build --release --manifest-path rust_core/Cargo.toml"
    )


class _KvCoreLib:
    def __init__(self, path: Path) -> None:
        self.lib = ctypes.CDLL(str(path))
        c_f32_p = ctypes.POINTER(ctypes.c_float)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)

        self.lib.kv_rademacher_fwht_f32.argtypes = [c_f32_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint64]
        self.lib.kv_rademacher_fwht_f32.restype = ctypes.c_int32

        self.lib.kv_pack_rows_f32.argtypes = [c_f32_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint8, c_u8_p, c_f32_p]
        self.lib.kv_pack_rows_f32.restype = ctypes.c_int32

        self.lib.kv_unpack_rows_f32.argtypes = [c_u8_p, c_f32_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint8, c_f32_p]
        self.lib.kv_unpack_rows_f32.restype = ctypes.c_int32

        self.lib.kv_packed_logits_f32.argtypes = [
            c_f32_p, ctypes.c_size_t, c_u8_p, c_f32_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint8, c_f32_p
        ]
        self.lib.kv_packed_logits_f32.restype = ctypes.c_int32


_CACHED_LIB: _KvCoreLib | None = None


def _get_lib() -> _KvCoreLib:
    global _CACHED_LIB
    if _CACHED_LIB is None:
        _CACHED_LIB = _KvCoreLib(_find_library())
    return _CACHED_LIB


def _check(code: int, fn: str) -> None:
    if code != 0:
        raise RuntimeError(f"{fn} failed with error code {code}")


def rademacher_fwht(arr: np.ndarray, seed: int = 42) -> np.ndarray:
    """Return a copy of 2D float32 array rotated by deterministic Rademacher + orthonormal FWHT."""
    out = np.ascontiguousarray(arr, dtype=np.float32).copy()
    if out.ndim != 2:
        raise ValueError("Expected 2D array")
    rows, cols = out.shape
    rc = _get_lib().lib.kv_rademacher_fwht_f32(
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), rows, cols, seed
    )
    _check(rc, "kv_rademacher_fwht_f32")
    return out


def pack_rows(arr: np.ndarray, bits: int) -> tuple[np.ndarray, np.ndarray]:
    """Quantize and bit-pack 2D float32 rows into (packed_u8, max_abs_scales_f32)."""
    x = np.ascontiguousarray(arr, dtype=np.float32)
    rows, cols = x.shape
    per_byte = 8 // bits
    packed = np.empty((rows, cols // per_byte), dtype=np.uint8)
    scales = np.empty((rows,), dtype=np.float32)
    rc = _get_lib().lib.kv_pack_rows_f32(
        x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        rows,
        cols,
        bits,
        packed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        scales.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    _check(rc, "kv_pack_rows_f32")
    return packed, scales


def packed_logits(
    q_rot: np.ndarray, packed_k: np.ndarray, scales_k: np.ndarray, bits: int
) -> np.ndarray:
    """Compute scaled causal attention logits Q_rot @ K_hat^T / sqrt(d) directly from packed bytes."""
    q = np.ascontiguousarray(q_rot, dtype=np.float32)
    pk = np.ascontiguousarray(packed_k, dtype=np.uint8)
    sk = np.ascontiguousarray(scales_k, dtype=np.float32)
    q_rows, cols = q.shape
    k_rows = pk.shape[0]
    logits = np.empty((q_rows, k_rows), dtype=np.float32)
    rc = _get_lib().lib.kv_packed_logits_f32(
        q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        q_rows,
        pk.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        sk.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        k_rows,
        cols,
        bits,
        logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    _check(rc, "kv_packed_logits_f32")
    return logits
