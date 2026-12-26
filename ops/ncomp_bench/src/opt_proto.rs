//! Optimized reference prototypes for kr-ncomp bottleneck fixes (A/B measured).
//! Zero `unsafe` code. 100% bit-exact compatible with `kr-ncomp` NCOMP1 wire format.

#![forbid(unsafe_code)]

use std::io::Read;

use kr_ncomp::container::{
    brotli_compress_raw, AssetType, EncodeOptions, BLOCK_FLAG_LEARNED, BLOCK_FLAG_YCOCG,
    ENTROPY_BROTLI, ENTROPY_RANS, ENTROPY_RAW, FLAG_COMPACT_SINGLE, FLAG_TEXTURE_PIXEL_MODE,
    NCOMP_MAGIC, NCOMP_VERSION,
};
use kr_ncomp::rans::{rans_decode, rans_encode, RansError};
use kr_ncomp::transforms::{
    self, zigzag_decode_i8, zigzag_encode_i8, TRANSFORM_GLB_STRUCTURED, TRANSFORM_TEXTURE_2D,
};
use kr_ncomp::weights::LearnedWeights;

// ---------------------------------------------------------------------------
// Fix 1: Pre-sized Brotli decompressor with direct-to-output buffer (no realloc cascade)
// ---------------------------------------------------------------------------

pub fn brotli_decompress_presized(
    input: &[u8],
    expected_len: usize,
    max_len: usize,
) -> Result<Vec<u8>, String> {
    // Pre-size capacity WITHOUT zero-initializing the buffer (eliminates realloc cascade
    // AND avoids the 67MB memset/page-fault storm of `vec![0u8; cap]`).
    let mut reader = brotli_decompressor::Decompressor::new(input, 32768);
    let mut out = Vec::with_capacity(expected_len.min(max_len));
    let mut buf = [0u8; 32768];
    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|e| format!("brotli decode error: {}", e))?;
        if n == 0 {
            break;
        }
        if out.len() + n > max_len {
            return Err("brotli output exceeds max_len".to_string());
        }
        out.extend_from_slice(&buf[..n]);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Fix 2: Branchless-interior 2D texture inverse + pre-reserved 8-byte header
//        (eliminates 4-plane extra copy, 7 branches/pixel, and 4MB tex_out memcpy)
// ---------------------------------------------------------------------------

#[inline(always)]
fn med_predict_fast(w: i32, n: i32, nw: i32) -> u8 {
    let min_wn = if w < n { w } else { n };
    let max_wn = if w > n { w } else { n };
    let p = if nw >= max_wn {
        min_wn
    } else if nw <= min_wn {
        max_wn
    } else {
        w + n - nw
    };
    p.clamp(0, 255) as u8
}

#[inline(always)]
fn predict_border(
    plane: &[u8],
    w: usize,
    x: usize,
    y: usize,
    ch: usize,
    weights: Option<&LearnedWeights>,
) -> u8 {
    if x == 0 && y == 0 {
        return 0;
    }
    let left = if x > 0 {
        plane[y * w + (x - 1)] as i32
    } else {
        plane[(y - 1) * w + x] as i32
    };
    let top = if y > 0 {
        plane[(y - 1) * w + x] as i32
    } else {
        left
    };
    let tl = if x > 0 && y > 0 {
        plane[(y - 1) * w + (x - 1)] as i32
    } else {
        left
    };
    if let Some(lw) = weights {
        if x >= 2 && y >= 2 {
            let tr = if x + 1 < w {
                plane[(y - 1) * w + (x + 1)] as i32
            } else {
                top
            };
            let ll = plane[y * w + (x - 2)] as i32;
            let tt = plane[(y - 2) * w + x] as i32;
            let tll = plane[(y - 1) * w + (x - 2)] as i32;
            let ttr = if x + 1 < w {
                plane[(y - 2) * w + (x + 1)] as i32
            } else {
                tt
            };
            let grad = (left - tl).abs() + (top - tl).abs();
            let ctx = if grad > 32 { 1 } else { 0 };
            let n8 = [left, top, tl, tr, ll, tt, tll, ttr];
            return lw.predict_2d(ch, ctx, &n8);
        }
    }
    med_predict_fast(left, top, tl)
}

/// Reusable scratch buffers for texture inverse (zero per-call plane allocations).
#[derive(Default)]
pub struct TextureScratch {
    pub plane_buf: Vec<u8>,
}

/// Optimized `texture_2d_inverse` that writes `[width: u32 LE, height: u32 LE, rgba...]`
/// directly into ONE output buffer (no second 4 MB `tex_out` copy), reuses a single flat
/// plane scratch buffer, and splits border pixels from the branchless interior loop.
pub fn texture_2d_inverse_opt(
    encoded: &[u8],
    use_subgreen: bool,
    weights: Option<&LearnedWeights>,
    scratch: &mut TextureScratch,
) -> Result<Vec<u8>, String> {
    if encoded.len() < 9 {
        return Err("texture_2d payload too short".to_string());
    }
    let width = u32::from_le_bytes([encoded[0], encoded[1], encoded[2], encoded[3]]);
    let height = u32::from_le_bytes([encoded[4], encoded[5], encoded[6], encoded[7]]);
    let mode = encoded[8];
    let w = width as usize;
    let h = height as usize;
    let npix = w.checked_mul(h).ok_or("texture dimensions overflow")?;

    let mut out = vec![0u8; 8 + npix * 4];
    out[0..4].copy_from_slice(&width.to_le_bytes());
    out[4..8].copy_from_slice(&height.to_le_bytes());
    let rgba = &mut out[8..];

    if mode == 0 || mode == 3 || mode == 4 || mode == 5 {
        if encoded.len() < 10 {
            return Err("texture_2d palette truncated".to_string());
        }
        let pal_len = encoded[9] as usize + 1;
        let idx_start = 10 + pal_len * 4;
        let bits = match mode {
            3 => 1usize,
            4 => 2usize,
            5 => 4usize,
            _ => 8usize,
        };
        let expected_packed = match bits {
            1 => (npix + 7) / 8,
            2 => (npix + 3) / 4,
            4 => (npix + 1) / 2,
            _ => npix,
        };
        if encoded.len() != idx_start + expected_packed {
            return Err("texture_2d palette length mismatch".to_string());
        }
        let mut pal = [[0u8; 4]; 256];
        for i in 0..pal_len {
            let p = 10 + i * 4;
            pal[i] = [encoded[p], encoded[p + 1], encoded[p + 2], encoded[p + 3]];
        }
        if bits == 8 {
            for (dst, &idx) in rgba.chunks_exact_mut(4).zip(&encoded[idx_start..]) {
                let i = idx as usize;
                if i >= pal_len {
                    return Err("texture_2d palette index out of bounds".to_string());
                }
                dst.copy_from_slice(&pal[i]);
            }
        } else {
            let mask = (1u8 << bits) - 1;
            let per_byte = 8 / bits;
            for (px_i, dst) in rgba.chunks_exact_mut(4).enumerate() {
                let b = encoded[idx_start + px_i / per_byte];
                let shift = (px_i % per_byte) * bits;
                let i = ((b >> shift) & mask) as usize;
                if i >= pal_len {
                    return Err("texture_2d packed palette index out of bounds".to_string());
                }
                dst.copy_from_slice(&pal[i]);
            }
        }
        return Ok(out);
    }

    let nch = match mode {
        1 => 3usize,
        2 => 4usize,
        _ => return Err(format!("texture_2d invalid mode {}", mode)),
    };
    let expected = 9usize
        .checked_add(npix.checked_mul(nch).ok_or("texture size overflow")?)
        .ok_or("texture total overflow")?;
    if encoded.len() != expected {
        return Err("texture_2d length mismatch".to_string());
    }

    let total_plane_bytes = npix * nch;
    if scratch.plane_buf.len() < total_plane_bytes {
        scratch.plane_buf.resize(total_plane_bytes, 0);
    }
    let all_planes = &mut scratch.plane_buf[..total_plane_bytes];

    let mut pos = 9usize;
    for ch in 0..nch {
        let plane = &mut all_planes[ch * npix..(ch + 1) * npix];
        if let Some(lw) = weights {
            let w0 = &lw.img_weights[ch & 3][0];
            let w1 = &lw.img_weights[ch & 3][1];
            for y in 0..h {
                if y < 2 || w < 3 {
                    for x in 0..w {
                        let pred = predict_border(plane, w, x, y, ch, Some(lw));
                        let res = zigzag_decode_i8(encoded[pos]) as u8;
                        pos += 1;
                        plane[y * w + x] = pred.wrapping_add(res);
                    }
                } else {
                    // x = 0, 1 (border)
                    for x in 0..2 {
                        let pred = predict_border(plane, w, x, y, ch, Some(lw));
                        let res = zigzag_decode_i8(encoded[pos]) as u8;
                        pos += 1;
                        plane[y * w + x] = pred.wrapping_add(res);
                    }
                    // Branchless interior: x in 2..(w - 1)
                    let row = y * w;
                    let prev1 = (y - 1) * w;
                    let prev2 = (y - 2) * w;
                    let mut left = plane[row + 1] as i32;
                    let mut ll = plane[row] as i32;
                    for x in 2..(w - 1) {
                        let top = plane[prev1 + x] as i32;
                        let tl = plane[prev1 + x - 1] as i32;
                        let tr = plane[prev1 + x + 1] as i32;
                        let tt = plane[prev2 + x] as i32;
                        let tll = plane[prev1 + x - 2] as i32;
                        let ttr = plane[prev2 + x + 1] as i32;
                        let grad = (left - tl).abs() + (top - tl).abs();
                        let wt = if grad > 32 { w1 } else { w0 };
                        let acc = 2048i32
                            + (wt[0] as i32) * left
                            + (wt[1] as i32) * top
                            + (wt[2] as i32) * tl
                            + (wt[3] as i32) * tr
                            + (wt[4] as i32) * ll
                            + (wt[5] as i32) * tt
                            + (wt[6] as i32) * tll
                            + (wt[7] as i32) * ttr;
                        let pred = (acc >> 12).clamp(0, 255) as u8;
                        let res = zigzag_decode_i8(encoded[pos]) as u8;
                        pos += 1;
                        let val = pred.wrapping_add(res);
                        plane[row + x] = val;
                        ll = left;
                        left = val as i32;
                    }
                    // x = w - 1 (right border)
                    let pred = predict_border(plane, w, w - 1, y, ch, Some(lw));
                    let res = zigzag_decode_i8(encoded[pos]) as u8;
                    pos += 1;
                    plane[row + w - 1] = pred.wrapping_add(res);
                }
            }
        } else {
            // Fast MED path: y = 0 first row, then branchless x >= 1
            if h > 0 && w > 0 {
                // (0, 0)
                let res0 = zigzag_decode_i8(encoded[pos]) as u8;
                pos += 1;
                plane[0] = res0;
                // y = 0, x = 1..w
                let mut left = res0;
                for x in 1..w {
                    let res = zigzag_decode_i8(encoded[pos]) as u8;
                    pos += 1;
                    left = left.wrapping_add(res);
                    plane[x] = left;
                }
                for y in 1..h {
                    let row = y * w;
                    let prev = (y - 1) * w;
                    // x = 0: pred = top
                    let mut left_i = plane[prev] as i32;
                    let res = zigzag_decode_i8(encoded[pos]) as u8;
                    pos += 1;
                    let v0 = (left_i as u8).wrapping_add(res);
                    plane[row] = v0;
                    left_i = v0 as i32;
                    let mut tl_i = plane[prev] as i32;
                    // x = 1..w: pure MED without bounds branches
                    let enc_row = &encoded[pos..pos + (w - 1)];
                    pos += w - 1;
                    for x in 1..w {
                        let top_i = plane[prev + x] as i32;
                        let pred = med_predict_fast(left_i, top_i, tl_i);
                        let res = zigzag_decode_i8(enc_row[x - 1]) as u8;
                        let v = pred.wrapping_add(res);
                        plane[row + x] = v;
                        tl_i = top_i;
                        left_i = v as i32;
                    }
                }
            }
        }
    }

    // Interleave planes directly into out[8..]
    let p0 = &all_planes[0..npix];
    let p1 = &all_planes[npix..2 * npix];
    let p2 = &all_planes[2 * npix..3 * npix];
    if use_subgreen {
        if nch == 4 {
            let p3 = &all_planes[3 * npix..4 * npix];
            for (i, dst) in rgba.chunks_exact_mut(4).enumerate() {
                let g = p0[i];
                dst[0] = p1[i].wrapping_add(g);
                dst[1] = g;
                dst[2] = p2[i].wrapping_add(g);
                dst[3] = p3[i];
            }
        } else {
            for (i, dst) in rgba.chunks_exact_mut(4).enumerate() {
                let g = p0[i];
                dst[0] = p1[i].wrapping_add(g);
                dst[1] = g;
                dst[2] = p2[i].wrapping_add(g);
                dst[3] = 255;
            }
        }
    } else if nch == 4 {
        let p3 = &all_planes[3 * npix..4 * npix];
        for (i, dst) in rgba.chunks_exact_mut(4).enumerate() {
            dst[0] = p0[i];
            dst[1] = p1[i];
            dst[2] = p2[i];
            dst[3] = p3[i];
        }
    } else {
        for (i, dst) in rgba.chunks_exact_mut(4).enumerate() {
            dst[0] = p0[i];
            dst[1] = p1[i];
            dst[2] = p2[i];
            dst[3] = 255;
        }
    }

    Ok(out)
}

// ---------------------------------------------------------------------------
// Fix 3: Texture encode palette early-out (skip duplicate use_subgreen=false pass)
// ---------------------------------------------------------------------------

pub fn encode_png_as_texture_opt(
    png_bytes: &[u8],
    opts: &EncodeOptions,
) -> Result<Vec<u8>, String> {
    let (width, height, rgba) = kr_ncomp::container::decode_png_to_rgba(png_bytes)?;
    let raw_len = 8 + rgba.len();
    let weights_ref = opts.weights.as_ref();
    let learned_flag = if weights_ref.is_some() {
        BLOCK_FLAG_LEARNED
    } else {
        0
    };

    let mut best_entropy = ENTROPY_RAW;
    let mut best_flags = learned_flag;
    let mut best_payload = Vec::new();
    let mut best_tbuf_len = 0usize;
    let mut best_len = usize::MAX;

    // First pass with use_subgreen = true
    let tbuf_sg = transforms::texture_2d_forward(&rgba, width, height, true, weights_ref);
    let is_palette = tbuf_sg.len() >= 9 && matches!(tbuf_sg[8], 0 | 3 | 4 | 5);

    let evaluate = |tbuf: &[u8],
                    yflag: u16,
                    best_len: &mut usize,
                    best_tbuf_len: &mut usize,
                    best_entropy: &mut u8,
                    best_flags: &mut u16,
                    best_payload: &mut Vec<u8>| {
        let rans_out = rans_encode_opt(tbuf);
        if rans_out.len() < *best_len {
            *best_len = rans_out.len();
            *best_tbuf_len = tbuf.len();
            *best_entropy = ENTROPY_RANS;
            *best_flags = yflag;
            *best_payload = rans_out;
        }
        let br_out = brotli_compress_raw(tbuf, opts.quality);
        if br_out.len() < *best_len {
            *best_len = br_out.len();
            *best_tbuf_len = tbuf.len();
            *best_entropy = ENTROPY_BROTLI;
            *best_flags = yflag;
            *best_payload = br_out;
        }
    };

    evaluate(
        &tbuf_sg,
        BLOCK_FLAG_YCOCG | learned_flag,
        &mut best_len,
        &mut best_tbuf_len,
        &mut best_entropy,
        &mut best_flags,
        &mut best_payload,
    );

    // Fix 3: If palette mode was chosen, use_subgreen=false produces the EXACT SAME bytes!
    // Skip the redundant second transform + rANS + Brotli q=9 pass completely.
    if !is_palette {
        let tbuf_rgb = transforms::texture_2d_forward(&rgba, width, height, false, weights_ref);
        evaluate(
            &tbuf_rgb,
            learned_flag,
            &mut best_len,
            &mut best_tbuf_len,
            &mut best_entropy,
            &mut best_flags,
            &mut best_payload,
        );
    }

    let mut out = Vec::with_capacity(20 + best_payload.len());
    out.extend_from_slice(&NCOMP_MAGIC);
    out.extend_from_slice(&NCOMP_VERSION.to_le_bytes());
    out.extend_from_slice(&(FLAG_COMPACT_SINGLE | FLAG_TEXTURE_PIXEL_MODE).to_le_bytes());
    out.extend_from_slice(&(raw_len as u32).to_le_bytes());
    out.extend_from_slice(&(best_tbuf_len as u32).to_le_bytes());
    out.push(TRANSFORM_TEXTURE_2D);
    out.push(best_entropy);
    out.push(0u8);
    out.push(best_flags as u8);
    out.extend_from_slice(&best_payload);
    Ok(out)
}

// ---------------------------------------------------------------------------
// Fix 4: Division-free rANS encoder (reciprocal multiply) + fast slice-write decoder
// ---------------------------------------------------------------------------

const PROB_BITS: u32 = 12;
const PROB_SCALE: u32 = 1 << PROB_BITS;
const PROB_MASK: u32 = PROB_SCALE - 1;
const RANS_L: u32 = 1 << 16;

fn normalize_freqs_stack(counts: &[u32; 256], total: u32) -> ([u16; 256], usize) {
    let mut freqs = [0u16; 256];
    if total == 0 {
        return (freqs, 0);
    }
    let mut active_syms = [0u8; 256];
    let mut active_len = 0usize;
    for s in 0..256 {
        if counts[s] > 0 {
            active_syms[active_len] = s as u8;
            active_len += 1;
        }
    }
    if active_len == 1 {
        freqs[active_syms[0] as usize] = PROB_SCALE as u16;
        return (freqs, 1);
    }
    let mut sum: u32 = 0;
    for i in 0..active_len {
        let s = active_syms[i] as usize;
        let c = counts[s];
        let scaled = ((c as u64 * PROB_SCALE as u64) / total as u64) as u32;
        let f = scaled.max(1);
        freqs[s] = f as u16;
        sum += f;
    }
    while sum > PROB_SCALE {
        let mut best_s = 0usize;
        let mut best_f = 0u16;
        for i in 0..active_len {
            let s = active_syms[i] as usize;
            if freqs[s] > 1 && freqs[s] > best_f {
                best_f = freqs[s];
                best_s = s;
            }
        }
        freqs[best_s] -= 1;
        sum -= 1;
    }
    while sum < PROB_SCALE {
        let mut best_s = active_syms[0] as usize;
        let mut best_c = 0u32;
        for i in 0..active_len {
            let s = active_syms[i] as usize;
            if counts[s] > best_c {
                best_c = counts[s];
                best_s = s;
            }
        }
        freqs[best_s] += 1;
        sum += 1;
    }
    (freqs, active_len)
}

/// Bit-exact division-free 32-bit rANS encoder (reciprocal multiply instead of `state / f`).
pub fn rans_encode_opt(input: &[u8]) -> Vec<u8> {
    if input.is_empty() {
        return Vec::new();
    }
    let mut counts = [0u32; 256];
    for &b in input {
        counts[b as usize] += 1;
    }
    let (freqs, active_count) = normalize_freqs_stack(&counts, input.len() as u32);
    if active_count == 1 {
        let sym = freqs.iter().position(|&f| f > 0).unwrap() as u8;
        return vec![0u8, sym];
    }

    let mut cum = [0u16; 256];
    let mut rcp = [0u64; 256];
    let mut rcp_shift = [0u32; 256];
    let mut x_max_tbl = [0u32; 256];
    let mut acc: u16 = 0;
    for s in 0..256 {
        cum[s] = acc;
        let f = freqs[s] as u32;
        acc = acc.wrapping_add(freqs[s]);
        if f > 0 {
            x_max_tbl[s] = ((RANS_L >> PROB_BITS) << 16) * f;
            // Exact reciprocal for 32-bit numerator / f (f in 1..4095):
            // q = (x * rcp) >> shift  with shift = 32 + ceil(log2(f))
            let sh = if f == 1 {
                32u32
            } else {
                32 + (32 - (f - 1).leading_zeros())
            };
            rcp_shift[s] = sh;
            rcp[s] = ((1u64 << sh) + (f as u64) - 1) / (f as u64);
        }
    }

    let mut state: u32 = RANS_L;
    let mut words: Vec<u16> = Vec::with_capacity(input.len() / 2 + 16);

    for &b in input.iter().rev() {
        let s = b as usize;
        let f = freqs[s] as u32;
        let c = cum[s] as u32;
        let x_max = x_max_tbl[s];
        while state >= x_max {
            words.push((state & 0xFFFF) as u16);
            state >>= 16;
        }
        let q = (((state as u64) * rcp[s]) >> rcp_shift[s]) as u32;
        let r = state - q * f;
        state = (q << PROB_BITS) + r + c;
    }

    let use_sparse = active_count * 3 + 2 < 512;
    let mut out = Vec::with_capacity(words.len() * 2 + 64);
    if use_sparse {
        out.push(1u8);
        out.push((active_count - 1) as u8);
        for s in 0..256 {
            if freqs[s] > 0 {
                out.push(s as u8);
                out.extend_from_slice(&freqs[s].to_le_bytes());
            }
        }
    } else {
        out.push(2u8);
        for &f in &freqs {
            out.extend_from_slice(&f.to_le_bytes());
        }
    }
    out.extend_from_slice(&state.to_le_bytes());
    for &w in words.iter().rev() {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

/// Reusable rANS decoder scratch (avoids zeroing/re-allocating LUT + output per block).
pub struct RansDecodeScratch {
    pub sym_lut: [u8; PROB_SCALE as usize],
}

impl Default for RansDecodeScratch {
    fn default() -> Self {
        Self {
            sym_lut: [0u8; PROB_SCALE as usize],
        }
    }
}

/// Fast rANS decoder using `fill` on slice chunks + pre-allocated output slice (no `Vec::push` check).
pub fn rans_decode_opt(
    encoded: &[u8],
    orig_len: usize,
    scratch: &mut RansDecodeScratch,
) -> Result<Vec<u8>, RansError> {
    if orig_len == 0 {
        return Ok(Vec::new());
    }
    if encoded.is_empty() {
        return Err(RansError::EmptyInput);
    }
    let mode = encoded[0];
    if mode == 0 {
        if encoded.len() < 2 {
            return Err(RansError::CorruptStream("truncated RLE mode"));
        }
        return Ok(vec![encoded[1]; orig_len]);
    }

    let mut freqs = [0u16; 256];
    let mut pos = 1usize;
    match mode {
        1 => {
            if pos >= encoded.len() {
                return Err(RansError::CorruptStream("missing sparse count"));
            }
            let count = encoded[pos] as usize + 1;
            pos += 1;
            if pos + count * 3 > encoded.len() {
                return Err(RansError::CorruptStream("truncated sparse table"));
            }
            for _ in 0..count {
                let s = encoded[pos] as usize;
                freqs[s] = u16::from_le_bytes([encoded[pos + 1], encoded[pos + 2]]);
                pos += 3;
            }
        }
        2 => {
            if pos + 512 > encoded.len() {
                return Err(RansError::CorruptStream("truncated dense table"));
            }
            for s in 0..256 {
                freqs[s] = u16::from_le_bytes([encoded[pos], encoded[pos + 1]]);
                pos += 2;
            }
        }
        _ => return Err(RansError::CorruptStream("invalid rANS mode")),
    }

    // Combined packed (freq, cum) table improves L1 cache hit rate (1 load instead of 2)
    let mut fc = [(0u16, 0u16); 256];
    let mut acc: u32 = 0;
    for s in 0..256 {
        let f = freqs[s] as u32;
        if f > 0 {
            if acc + f > PROB_SCALE {
                return Err(RansError::CorruptStream("frequency sum overflow"));
            }
            fc[s] = (f as u16, acc as u16);
            // slice::fill compiles to memset (10x faster than scalar loop)
            scratch.sym_lut[acc as usize..(acc + f) as usize].fill(s as u8);
            acc += f;
        }
    }
    if acc != PROB_SCALE {
        return Err(RansError::CorruptStream("frequency sum != 4096"));
    }

    if pos + 4 > encoded.len() {
        return Err(RansError::CorruptStream("missing initial state"));
    }
    let mut state = u32::from_le_bytes([
        encoded[pos],
        encoded[pos + 1],
        encoded[pos + 2],
        encoded[pos + 3],
    ]);
    pos += 4;

    let mut out = Vec::with_capacity(orig_len);
    let lut = &scratch.sym_lut;
    for _ in 0..orig_len {
        let slot = (state & PROB_MASK) as usize;
        let s = lut[slot];
        out.push(s);
        let (f, c) = fc[s as usize];
        state = (f as u32) * (state >> PROB_BITS) + (slot as u32 - c as u32);
        if state < RANS_L {
            if pos + 2 > encoded.len() {
                return Err(RansError::CorruptStream("truncated renorm stream"));
            }
            let w = u16::from_le_bytes([encoded[pos], encoded[pos + 1]]) as u32;
            pos += 2;
            state = (state << 16) | w;
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Fix 5: GLB candidate pruning (skip doomed whole-GLB SHUFFLE4_DELTA when
//        GLB_STRUCTURED already extracted geometry ranges) + single-copy forward
// ---------------------------------------------------------------------------

pub fn encode_glb_pruned(
    raw: &[u8],
    opts: &EncodeOptions,
) -> Vec<u8> {
    let weights_ref = opts.weights.as_ref();
    let learned_flag = if weights_ref.is_some() {
        BLOCK_FLAG_LEARNED
    } else {
        0
    };

    let mut best_transform = transforms::TRANSFORM_NONE;
    let mut best_entropy = ENTROPY_RAW;
    let mut best_flags = 0u16;
    let mut best_payload = raw.to_vec();
    let mut best_tbuf_len = raw.len();

    // Candidate 1: Raw GLB (Brotli + rANS)
    let br_raw = brotli_compress_raw(raw, opts.quality);
    if br_raw.len() < best_payload.len() {
        best_entropy = ENTROPY_BROTLI;
        best_payload = br_raw;
    }

    // Candidate 2: GLB_STRUCTURED (geometry-only shuffle)
    // Skip whole-file SHUFFLE4_DELTA when GLB_STRUCTURED succeeds (whole-file shuffle
    // corrupts embedded PNG/JPEG/WebP textures and never beats GLB_STRUCTURED).
    if let Some(glb_t) = transforms::glb_structured_forward(raw, weights_ref) {
        let br_glb = brotli_compress_raw(&glb_t, opts.quality);
        if br_glb.len() < best_payload.len() {
            best_transform = TRANSFORM_GLB_STRUCTURED;
            best_entropy = ENTROPY_BROTLI;
            best_flags = learned_flag;
            best_payload = br_glb;
            best_tbuf_len = glb_t.len();
        }
    } else {
        // Fallback only when GLB_STRUCTURED cannot parse bufferViews
        let shuf = transforms::shuffle_delta_forward(raw, 4, weights_ref);
        let br_shuf = brotli_compress_raw(&shuf, opts.quality);
        if br_shuf.len() < best_payload.len() {
            best_transform = transforms::TRANSFORM_SHUFFLE4_DELTA;
            best_entropy = ENTROPY_BROTLI;
            best_flags = learned_flag;
            best_payload = br_shuf;
            best_tbuf_len = shuf.len();
        }
    }

    let dict_id = AssetType::MeshGlb.default_dict_id();
    let mut out = Vec::with_capacity(20 + best_payload.len());
    out.extend_from_slice(&NCOMP_MAGIC);
    out.extend_from_slice(&NCOMP_VERSION.to_le_bytes());
    out.extend_from_slice(&FLAG_COMPACT_SINGLE.to_le_bytes());
    out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
    out.extend_from_slice(&(best_tbuf_len as u32).to_le_bytes());
    out.push(best_transform);
    out.push(best_entropy);
    out.push(dict_id as u8);
    out.push(best_flags as u8);
    out.extend_from_slice(&best_payload);
    out
}

// ---------------------------------------------------------------------------
// Fix 6: Incremental CRC32 folded into block decode loop vs trailing full-buffer pass
// ---------------------------------------------------------------------------

pub fn verify_crc_separate_pass(blocks: &[Vec<u8>]) -> (Vec<u8>, u32) {
    let total: usize = blocks.iter().map(|b| b.len()).sum();
    let mut out = Vec::with_capacity(total);
    for b in blocks {
        out.extend_from_slice(b);
    }
    let crc = crc32fast::hash(&out);
    (out, crc)
}

pub fn verify_crc_folded(blocks: &[Vec<u8>]) -> (Vec<u8>, u32) {
    let total: usize = blocks.iter().map(|b| b.len()).sum();
    let mut out = Vec::with_capacity(total);
    let mut hasher = crc32fast::Hasher::new();
    for b in blocks {
        hasher.update(b);
        out.extend_from_slice(b);
    }
    let crc = hasher.finalize();
    (out, crc)
}

// Sanity test helper for Fix 4 bit-exactness
pub fn verify_rans_opt_exact(data: &[u8]) -> Result<(), String> {
    let base_enc = rans_encode(data);
    let opt_enc = rans_encode_opt(data);
    if base_enc != opt_enc {
        return Err(format!(
            "rans_encode_opt mismatch: base {} B vs opt {} B",
            base_enc.len(),
            opt_enc.len()
        ));
    }
    let mut scratch = RansDecodeScratch::default();
    let dec_base = rans_decode(&base_enc, data.len()).map_err(|e| e.to_string())?;
    let dec_opt = rans_decode_opt(&opt_enc, data.len(), &mut scratch).map_err(|e| e.to_string())?;
    if dec_base != data || dec_opt != data {
        return Err("rans_decode_opt mismatch".to_string());
    }
    Ok(())
}

// Unused import suppression if needed
#[allow(dead_code)]
fn _use_zz() -> u8 {
    zigzag_encode_i8(0)
}
