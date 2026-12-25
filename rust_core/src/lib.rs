//! Zero-dependency kernels for O(d log d) orthogonal rotation and bit-packed KV compression.

use std::slice;

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn rademacher_sign(seed: u64, idx: usize) -> f32 {
    let mut state = seed ^ (idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    if (splitmix64(&mut state) & 1) == 0 {
        1.0
    } else {
        -1.0
    }
}

/// Orthonormal in-place Fast Walsh-Hadamard Transform on a power-of-2 slice.
pub fn fwht_inplace(buf: &mut [f32]) -> Result<(), i32> {
    let n = buf.len();
    if n == 0 || !n.is_power_of_two() {
        return Err(-2);
    }
    let mut h = 1;
    while h < n {
        let step = h * 2;
        for chunk in buf.chunks_exact_mut(step) {
            let (left, right) = chunk.split_at_mut(h);
            for (a, b) in left.iter_mut().zip(right.iter_mut()) {
                let x = *a;
                let y = *b;
                *a = x + y;
                *b = x - y;
            }
        }
        h = step;
    }
    let inv_sqrt_n = 1.0 / (n as f32).sqrt();
    for v in buf.iter_mut() {
        *v *= inv_sqrt_n;
    }
    Ok(())
}

/// Apply x -> H (D x) per row in-place, where D is deterministic +-1 and H is orthonormal Hadamard.
pub fn rademacher_fwht_rows(
    data: &mut [f32],
    rows: usize,
    cols: usize,
    seed: u64,
) -> Result<(), i32> {
    if cols == 0 || !cols.is_power_of_two() || data.len() != rows * cols {
        return Err(-2);
    }
    for row in data.chunks_exact_mut(cols) {
        for (j, val) in row.iter_mut().enumerate() {
            *val *= rademacher_sign(seed, j);
        }
        fwht_inplace(row)?;
    }
    Ok(())
}

/// Symmetric mid-rise quantization into all 2^bits levels (bits in {2, 4}), tightly bit-packed.
pub fn quantize_pack_row(row: &[f32], bits: u8, out_packed: &mut [u8]) -> Result<f32, i32> {
    let cols = row.len();
    let per_byte = match bits {
        2 => 4usize,
        4 => 2usize,
        _ => return Err(-3),
    };
    if cols % per_byte != 0 || out_packed.len() != cols / per_byte {
        return Err(-2);
    }

    let max_abs = row.iter().fold(0.0f32, |m, &x| m.max(x.abs())).max(1e-8);
    let levels = ((1u32 << bits) - 1) as f32;
    let mask = (1u8 << bits) - 1;

    for (byte_idx, chunk) in row.chunks_exact(per_byte).enumerate() {
        let mut packed: u8 = 0;
        for (slot, &val) in chunk.iter().enumerate() {
            // Map [-max_abs, +max_abs] -> [0, levels] uniformly so all 2^bits states are used.
            let norm = (val / max_abs).clamp(-1.0, 1.0);
            let q = ((norm + 1.0) * 0.5 * levels).round() as u8;
            packed |= (q & mask) << (slot * (bits as usize));
        }
        out_packed[byte_idx] = packed;
    }

    Ok(max_abs)
}

pub fn dequantize_unpack_row(
    packed: &[u8],
    bits: u8,
    max_abs: f32,
    out_row: &mut [f32],
) -> Result<(), i32> {
    let cols = out_row.len();
    let per_byte = match bits {
        2 => 4usize,
        4 => 2usize,
        _ => return Err(-3),
    };
    if cols % per_byte != 0 || packed.len() != cols / per_byte {
        return Err(-2);
    }

    let levels = ((1u32 << bits) - 1) as f32;
    let mask = (1u8 << bits) - 1;

    for (byte_idx, &byte) in packed.iter().enumerate() {
        let base = byte_idx * per_byte;
        for slot in 0..per_byte {
            let q = ((byte >> (slot * (bits as usize))) & mask) as f32;
            let norm = (2.0 * q / levels) - 1.0;
            out_row[base + slot] = norm * max_abs;
        }
    }
    Ok(())
}

/// Fused dot product between an FP32 query vector and a bit-packed key row without allocating.
pub fn dot_packed_q_k(
    q_row: &[f32],
    packed_k: &[u8],
    bits: u8,
    max_abs: f32,
) -> Result<f32, i32> {
    let cols = q_row.len();
    let per_byte = match bits {
        2 => 4usize,
        4 => 2usize,
        _ => return Err(-3),
    };
    if cols % per_byte != 0 || packed_k.len() != cols / per_byte {
        return Err(-2);
    }

    let levels = ((1u32 << bits) - 1) as f32;
    let mask = (1u8 << bits) - 1;
    let inv_half_levels = 2.0 / levels;

    let mut q_dot_code: f32 = 0.0;
    let mut q_sum: f32 = 0.0;

    for (byte_idx, &byte) in packed_k.iter().enumerate() {
        let base = byte_idx * per_byte;
        for slot in 0..per_byte {
            let qv = q_row[base + slot];
            let code = ((byte >> (slot * (bits as usize))) & mask) as f32;
            q_dot_code += qv * code;
            q_sum += qv;
        }
    }

    // Factor out affine scale: sum_j q_j * ((code_j * 2/levels - 1) * max_abs)
    Ok(max_abs * (inv_half_levels * q_dot_code - q_sum))
}

#[no_mangle]
pub unsafe extern "C" fn kv_rademacher_fwht_f32(
    data_ptr: *mut f32,
    rows: usize,
    cols: usize,
    seed: u64,
) -> i32 {
    if data_ptr.is_null() {
        return -1;
    }
    let len = match rows.checked_mul(cols) {
        Some(v) => v,
        None => return -2,
    };
    let slice = unsafe { slice::from_raw_parts_mut(data_ptr, len) };
    match rademacher_fwht_rows(slice, rows, cols, seed) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

#[no_mangle]
pub unsafe extern "C" fn kv_pack_rows_f32(
    data_ptr: *const f32,
    rows: usize,
    cols: usize,
    bits: u8,
    out_packed_ptr: *mut u8,
    out_scales_ptr: *mut f32,
) -> i32 {
    if data_ptr.is_null() || out_packed_ptr.is_null() || out_scales_ptr.is_null() {
        return -1;
    }
    let per_byte = match bits {
        2 => 4usize,
        4 => 2usize,
        _ => return -3,
    };
    if cols % per_byte != 0 {
        return -2;
    }
    let row_bytes = cols / per_byte;
    let data = unsafe { slice::from_raw_parts(data_ptr, rows * cols) };
    let packed = unsafe { slice::from_raw_parts_mut(out_packed_ptr, rows * row_bytes) };
    let scales = unsafe { slice::from_raw_parts_mut(out_scales_ptr, rows) };

    for r in 0..rows {
        let row_in = &data[r * cols..(r + 1) * cols];
        let row_out = &mut packed[r * row_bytes..(r + 1) * row_bytes];
        match quantize_pack_row(row_in, bits, row_out) {
            Ok(s) => scales[r] = s,
            Err(e) => return e,
        }
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn kv_unpack_rows_f32(
    packed_ptr: *const u8,
    scales_ptr: *const f32,
    rows: usize,
    cols: usize,
    bits: u8,
    out_data_ptr: *mut f32,
) -> i32 {
    if packed_ptr.is_null() || scales_ptr.is_null() || out_data_ptr.is_null() {
        return -1;
    }
    let per_byte = match bits {
        2 => 4usize,
        4 => 2usize,
        _ => return -3,
    };
    if cols % per_byte != 0 {
        return -2;
    }
    let row_bytes = cols / per_byte;
    let packed = unsafe { slice::from_raw_parts(packed_ptr, rows * row_bytes) };
    let scales = unsafe { slice::from_raw_parts(scales_ptr, rows) };
    let out_data = unsafe { slice::from_raw_parts_mut(out_data_ptr, rows * cols) };

    for r in 0..rows {
        let p_in = &packed[r * row_bytes..(r + 1) * row_bytes];
        let d_out = &mut out_data[r * cols..(r + 1) * cols];
        if let Err(e) = dequantize_unpack_row(p_in, bits, scales[r], d_out) {
            return e;
        }
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn kv_packed_logits_f32(
    q_ptr: *const f32,
    q_rows: usize,
    packed_k_ptr: *const u8,
    scales_k_ptr: *const f32,
    k_rows: usize,
    cols: usize,
    bits: u8,
    out_logits_ptr: *mut f32,
) -> i32 {
    if q_ptr.is_null()
        || packed_k_ptr.is_null()
        || scales_k_ptr.is_null()
        || out_logits_ptr.is_null()
    {
        return -1;
    }
    let per_byte = match bits {
        2 => 4usize,
        4 => 2usize,
        _ => return -3,
    };
    if cols % per_byte != 0 {
        return -2;
    }
    let row_bytes = cols / per_byte;
    let q = unsafe { slice::from_raw_parts(q_ptr, q_rows * cols) };
    let pk = unsafe { slice::from_raw_parts(packed_k_ptr, k_rows * row_bytes) };
    let sk = unsafe { slice::from_raw_parts(scales_k_ptr, k_rows) };
    let out = unsafe { slice::from_raw_parts_mut(out_logits_ptr, q_rows * k_rows) };

    let inv_sqrt_d = 1.0 / (cols as f32).sqrt();
    for i in 0..q_rows {
        let q_row = &q[i * cols..(i + 1) * cols];
        for j in 0..k_rows {
            let k_row = &pk[j * row_bytes..(j + 1) * row_bytes];
            match dot_packed_q_k(q_row, k_row, bits, sk[j]) {
                Ok(dot) => out[i * k_rows + j] = dot * inv_sqrt_d,
                Err(e) => return e,
            }
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fwht_preserves_l2_norm_and_inner_product() {
        let mut q: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.37).sin()).collect();
        let mut k: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.73).cos() * 3.0).collect();
        let dot_before: f32 = q.iter().zip(k.iter()).map(|(a, b)| a * b).sum();
        let norm_before: f32 = k.iter().map(|x| x * x).sum::<f32>().sqrt();

        rademacher_fwht_rows(&mut q, 1, 64, 12345).unwrap();
        rademacher_fwht_rows(&mut k, 1, 64, 12345).unwrap();

        let dot_after: f32 = q.iter().zip(k.iter()).map(|(a, b)| a * b).sum();
        let norm_after: f32 = k.iter().map(|x| x * x).sum::<f32>().sqrt();

        assert!((dot_before - dot_after).abs() < 1e-4);
        assert!((norm_before - norm_after).abs() < 1e-4);
    }

    #[test]
    fn packed_dot_matches_unpacked_roundtrip() {
        let q: Vec<f32> = (0..64).map(|i| ((i as f32) - 31.5) * 0.1).collect();
        let k: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.41).sin() * 4.0).collect();

        for &bits in &[2u8, 4u8] {
            let mut packed = vec![0u8; 64 / (8 / bits as usize)];
            let scale = quantize_pack_row(&k, bits, &mut packed).unwrap();

            let mut k_rec = vec![0.0f32; 64];
            dequantize_unpack_row(&packed, bits, scale, &mut k_rec).unwrap();

            let expected_dot: f32 = q.iter().zip(k_rec.iter()).map(|(a, b)| a * b).sum();
            let fused_dot = dot_packed_q_k(&q, &packed, bits, scale).unwrap();
            assert!((expected_dot - fused_dot).abs() < 1e-4);
        }
    }
}
