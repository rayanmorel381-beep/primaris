//! Optional bulk operations for the software RISC-V supervisor. Each call
//! borrows bounded guest slices. No host paths or handles.
#![allow(unexpected_cfgs)]
pub const BYTES: usize = 1 << 20;
pub const HASH: usize = 16;
pub const QUANT: usize = 17;
pub const COPY: usize = 18;
pub const ZERO: usize = 19;
pub const DOT_F64: usize = 20;
pub const DOT4_F64: usize = 21;
pub const TILE_F64: usize = 22;
pub const PROMPT_F64: usize = 23;
pub const SWIGLU_F64: usize = 24;
pub const ATTENTION_F64: usize = 25;
pub const ATTENTION_CELLS: usize = 8192;
pub const PROMPT_TOKENS: usize = 8;
pub const TILE_BYTES: usize = 32 << 20;
pub const TILE_ROWS: usize = 2048;

#[cfg(all(nnn_bulk, target_arch = "riscv64"))]
unsafe fn request(op: usize, first: usize, second: usize, bytes: usize, scale: u64) -> u64 {
    let result: u64;
    // SAFETY: the caller holds the input and output borrows until the
    // synchronous instruction returns. The implementation checks both spans.
    unsafe {
        core::arch::asm!("ecall", in("a7") op, inlateout("a0") first => result,
        in("a1") second, in("a2") bytes, in("a3") scale, options(nostack));
    }
    result
}

#[cfg(all(nnn_bulk, target_arch = "riscv64"))]
pub(super) fn hash(state: &mut [u32; 8], blocks: &[[u8; 64]]) -> bool {
    // SAFETY: state is writable and the complete source covers n whole blocks.
    unsafe {
        request(
            HASH,
            state.as_mut_ptr() as usize,
            blocks.as_ptr() as usize,
            core::mem::size_of_val(blocks),
            0,
        ) == 1
    }
}

#[cfg(all(nnn_bulk, target_arch = "riscv64"))]
pub fn quantized(values: &[u8], codes: &[u8], scale: f64) -> bool {
    if values.is_empty()
        || codes.len().checked_mul(8) != Some(values.len())
        || !scale.is_normal()
        || scale <= 0.
    {
        return false;
    }
    let mut peak = 0f64;
    for (x, q) in values.chunks(BYTES).zip(codes.chunks(BYTES / 8)) {
        // SAFETY: both immutable slices cover the exact number of words.
        let word = unsafe {
            request(
                QUANT,
                x.as_ptr() as usize,
                q.as_ptr() as usize,
                x.len(),
                scale.to_bits(),
            )
        };
        let maximum = f64::from_bits(word);
        if !maximum.is_finite() || maximum < 0. {
            return false;
        }
        peak = peak.max(maximum);
    }
    scale == if peak == 0. { 1. } else { peak / 127. }
}

#[cfg(all(nnn_bulk, target_arch = "riscv64"))]
pub fn copy_f64(source: &[u8], target: &mut [f64]) -> bool {
    if source.len() != core::mem::size_of_val(target) {
        return false;
    }
    for (src, dst) in source.chunks(BYTES).zip(target.chunks_mut(BYTES / 8)) {
        // SAFETY: all f64 bit patterns are valid. The slices cannot overlap.
        if unsafe {
            request(
                COPY,
                dst.as_mut_ptr() as usize,
                src.as_ptr() as usize,
                src.len(),
                0,
            )
        } != 1
        {
            return false;
        }
    }
    true
}

#[cfg(all(nnn_bulk, target_arch = "riscv64"))]
pub fn clear_f64(target: &mut [core::mem::MaybeUninit<f64>]) -> bool {
    for chunk in target.chunks_mut(BYTES / 8) {
        // SAFETY: all destination bytes are exclusively borrowed.
        if unsafe {
            request(
                ZERO,
                chunk.as_mut_ptr() as usize,
                0,
                core::mem::size_of_val(chunk),
                0,
            )
        } != 1
        {
            return false;
        }
    }
    true
}

#[cfg(all(nnn_bulk, target_arch = "riscv64"))]
pub fn reset_f64(target: &mut [f64]) -> bool {
    for chunk in target.chunks_mut(BYTES / 8) {
        // SAFETY: all destination bytes are exclusively borrowed.
        if unsafe {
            request(
                ZERO,
                chunk.as_mut_ptr() as usize,
                0,
                core::mem::size_of_val(chunk),
                0,
            )
        } != 1
        {
            return false;
        }
    }
    true
}

/// Compute an ordered inner product over two guest-owned spans. Chunking
/// carries forward the accumulator rather than reducing partial sums.
#[cfg(all(nnn_bulk, target_arch = "riscv64"))]
pub fn dot_f64(left: &[f64], right: &[f64]) -> Option<f64> {
    if left.is_empty() || left.len() != right.len() {
        return None;
    }
    let mut acc = 0f64;
    for (x, w) in left.chunks(BYTES / 8).zip(right.chunks(BYTES / 8)) {
        // SAFETY: both immutable slices cover exactly the same number of
        // words and remain borrowed until the synchronous ecall returns.
        acc = f64::from_bits(unsafe {
            request(
                DOT_F64,
                x.as_ptr() as usize,
                w.as_ptr() as usize,
                core::mem::size_of_val(x),
                acc.to_bits(),
            )
        });
    }
    acc.is_finite().then_some(acc)
}

/// Bounded tiles of independent projections. Each row accumulates in column order.
/// A wider input or an incomplete tile still uses the scalar instruction.
#[cfg(all(nnn_bulk, target_arch = "riscv64"))]
pub fn project_f64(x: &[f64], weights: &[f64], output: &mut [f64]) -> Option<()> {
    if x.is_empty() || x.len().checked_mul(output.len()) != Some(weights.len()) {
        return None;
    }
    let width = core::mem::size_of_val(x);
    let mut done = 0;
    if width <= BYTES / 4 {
        let limit = (TILE_BYTES / width).min(TILE_ROWS) / 4 * 4;
        while output.len() - done >= 4 {
            let count = (output.len() - done).min(limit) / 4 * 4;
            let rows = &weights[done * x.len()..(done + count) * x.len()];
            let dst = &mut output[done..done + count];
            let ok: usize;
            // SAFETY: all three borrows remain live until the host joins
            // its workers and returns. Each destination is exclusive.
            unsafe {
                core::arch::asm!("ecall", in("a7") TILE_F64,
                    inlateout("a0") x.as_ptr() as usize => ok,
                    in("a1") rows.as_ptr(), in("a2") width,
                    in("a3") dst.as_mut_ptr(), in("a4") count, options(nostack));
            }
            if ok != 1 {
                return None;
            }
            done += count;
        }
    }
    for (row, dst) in weights[done * x.len()..]
        .chunks_exact(x.len())
        .zip(&mut output[done..])
    {
        *dst = dot_f64(x, row)?;
    }
    Some(())
}

/// Project contiguous input vectors through the same matrix in a single pass.
/// Each ecall writes a bounded row range in each output vector.
#[cfg(all(nnn_bulk, target_arch = "riscv64"))]
pub fn prompt_f64(x: &[f64], weights: &[f64], out: &mut [f64], n: usize) -> Option<()> {
    if n == 1 {
        return project_f64(x, weights, out);
    }
    if !(2..=PROMPT_TOKENS).contains(&n)
        || x.is_empty()
        || out.is_empty()
        || !x.len().is_multiple_of(n)
        || !out.len().is_multiple_of(n)
    {
        return None;
    }
    let h = x.len() / n;
    let rows = out.len() / n;
    if h.checked_mul(rows) != Some(weights.len()) {
        return None;
    }
    let width = h.checked_mul(8)?;
    if width > BYTES / 4 {
        return None;
    }
    let limit = (TILE_BYTES / width).min(TILE_ROWS);
    for first in (0..rows).step_by(limit) {
        let count = (rows - first).min(limit);
        let tile = &weights[first * h..(first + count) * h];
        let ok: usize;
        // SAFETY: all inputs and the exclusive strided destination are live
        // through the synchronous call. The host checks each span.
        unsafe {
            core::arch::asm!("ecall", in("a7") PROMPT_F64,
                inlateout("a0") x.as_ptr() as usize => ok, in("a1") tile.as_ptr(),
                in("a2") width, in("a3") out[first..].as_mut_ptr(), in("a4") count,
                in("a5") n, in("a6") rows, options(nostack));
        }
        if ok != 1 {
            return None;
        }
    }
    Some(())
}

/// Each input row is [gate, up]. Compact the gated results in place.
#[cfg(all(nnn_bulk, target_arch = "riscv64"))]
pub fn swiglu_f64(values: &mut [f64], n: usize) -> Option<()> {
    if !(1..=PROMPT_TOKENS).contains(&n) || values.is_empty() || !values.len().is_multiple_of(2 * n)
    {
        return None;
    }
    let width = core::mem::size_of_val(values) / (2 * n);
    // SAFETY: the exclusively borrowed slice covers all inputs and outputs.
    let ok = unsafe { request(SWIGLU_F64, values.as_mut_ptr() as usize, n, width, 0) };
    (ok == 1).then_some(())
}

/// One causal query over key/value pairs. Exceeding the scratch or work
/// budget falls back to the guest's ordinary grouped attention.
#[cfg(all(nnn_bulk, target_arch = "riscv64"))]
pub fn attention_f64(
    heads: usize,
    kv_heads: usize,
    query: &[f64],
    history: &[f64],
    out: &mut [f64],
) -> bool {
    if heads == 0
        || kv_heads == 0
        || heads % kv_heads != 0
        || query.is_empty()
        || query.len() > ATTENTION_CELLS
        || query.len() != out.len()
        || query.len() % heads != 0
    {
        return false;
    }
    let width = query.len() / heads;
    let frame = 2 * width * kv_heads;
    let steps = history.len() / frame;
    if steps == 0 || history.len() % frame != 0 || steps > TILE_BYTES / (16 * query.len()) {
        return false;
    }
    let ok: usize;
    // SAFETY: the three checked spans stay borrowed until the synchronous
    // supervisor returns, and the sole writable span is exclusive.
    unsafe {
        core::arch::asm!("ecall", in("a7") ATTENTION_F64,
            inlateout("a0") query.as_ptr() as usize => ok,
            in("a1") history.as_ptr(), in("a2") out.as_mut_ptr(),
            in("a3") heads, in("a4") kv_heads, in("a5") width,
            in("a6") steps, options(nostack));
    }
    ok == 1
}
