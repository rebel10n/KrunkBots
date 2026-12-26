//! Reversible structural pre-transforms for binary compression:
//! 1. WASM / js2wasm section parser + Code section opcode/immediate stream splitter (100% bit-exact).
//! 2. x86/x86_64 BCJ CALL/JMP (E8/E9) relative-to-absolute address filter (100% bit-exact).
//! 3. Bytecode 2-byte wordcode even/odd de-interleaver (100% bit-exact).

fn read_u32_leb(data: &[u8], pos: &mut usize) -> Option<u32> {
    let mut res: u32 = 0;
    let mut shift = 0u32;
    for _ in 0..5 {
        if *pos >= data.len() {
            return None;
        }
        let b = data[*pos];
        *pos += 1;
        res |= ((b & 0x7F) as u32) << shift;
        if (b & 0x80) == 0 {
            return Some(res);
        }
        shift += 7;
    }
    None
}

fn skip_leb(data: &[u8], pos: &mut usize, max_bytes: usize) -> Option<usize> {
    let start = *pos;
    for _ in 0..max_bytes {
        if *pos >= data.len() {
            return None;
        }
        let b = data[*pos];
        *pos += 1;
        if (b & 0x80) == 0 {
            return Some(*pos - start);
        }
    }
    None
}

/// Split a single WASM function body's instruction stream into (opcodes, immediates).
/// Returns None if an unknown opcode or truncated immediate is encountered (caller falls back to raw body).
fn split_wasm_expr(expr: &[u8], opcodes: &mut Vec<u8>, imms: &mut Vec<u8>) -> bool {
    let mut p = 0usize;
    let n = expr.len();
    let mut local_ops = Vec::with_capacity(n / 2);
    let mut local_imms = Vec::with_capacity(n / 2);

    while p < n {
        let op = expr[p];
        p += 1;
        local_ops.push(op);
        let imm_start = p;
        match op {
            // 0-byte immediate control/parametric/numeric/conv/sign-ext ops
            0x00 | 0x01 | 0x05 | 0x0B | 0x0F | 0x1A | 0x1B
            | 0x45..=0xC4 => {}
            // block / loop / if: blocktype (0x40 or valtype or s33 LEB)
            0x02 | 0x03 | 0x04 => {
                if p >= n {
                    return false;
                }
                if expr[p] == 0x40 || (expr[p] >= 0x6F && expr[p] <= 0x7F) {
                    p += 1;
                } else if skip_leb(expr, &mut p, 5).is_none() {
                    return false;
                }
            }
            // single LEB32 immediate: br, br_if, call, local.*, global.*, table.get/set, memory.size/grow, ref.null
            0x0C | 0x0D | 0x10 | 0x20..=0x26 | 0x3F | 0x40 | 0xD0 | 0xD2 => {
                if skip_leb(expr, &mut p, 5).is_none() {
                    return false;
                }
            }
            // call_indirect: type_idx (leb32) + table_idx (leb32)
            0x11 => {
                if skip_leb(expr, &mut p, 5).is_none() || skip_leb(expr, &mut p, 5).is_none() {
                    return false;
                }
            }
            // br_table: vec(label_idx) + default_label_idx
            0x0E => {
                let Some(cnt) = read_u32_leb(expr, &mut p) else {
                    return false;
                };
                if cnt > 65536 {
                    return false;
                }
                for _ in 0..=cnt {
                    if skip_leb(expr, &mut p, 5).is_none() {
                        return false;
                    }
                }
            }
            // select t*: vec(valtype)
            0x1C => {
                let Some(cnt) = read_u32_leb(expr, &mut p) else {
                    return false;
                };
                if p + (cnt as usize) > n {
                    return false;
                }
                p += cnt as usize;
            }
            // memory loads/stores: align (leb32) + offset (leb32)
            0x28..=0x3E => {
                if skip_leb(expr, &mut p, 5).is_none() || skip_leb(expr, &mut p, 5).is_none() {
                    return false;
                }
            }
            // i32.const (s32 LEB, up to 5 bytes)
            0x41 => {
                if skip_leb(expr, &mut p, 5).is_none() {
                    return false;
                }
            }
            // i64.const (s64 LEB, up to 10 bytes)
            0x42 => {
                if skip_leb(expr, &mut p, 10).is_none() {
                    return false;
                }
            }
            // f32.const (4 bytes)
            0x43 => {
                if p + 4 > n {
                    return false;
                }
                p += 4;
            }
            // f64.const (8 bytes)
            0x44 => {
                if p + 8 > n {
                    return false;
                }
                p += 8;
            }
            // ref.is_null
            0xD1 => {}
            // 0xFC prefix (saturating trunc, bulk memory, table ops)
            0xFC => {
                let Some(sub) = read_u32_leb(expr, &mut p) else {
                    return false;
                };
                if sub <= 7 {
                    // saturating trunc: no extra imm
                } else if sub == 8 || sub == 10 || sub == 12 || sub == 14 {
                    // memory.init / memory.copy / table.init / table.copy: 2 lebs
                    if skip_leb(expr, &mut p, 5).is_none() || skip_leb(expr, &mut p, 5).is_none() {
                        return false;
                    }
                } else if sub == 9 || sub == 11 || sub == 13 || (15..=17).contains(&sub) {
                    // data.drop / memory.fill / elem.drop / table.grow/size/fill: 1 leb
                    if skip_leb(expr, &mut p, 5).is_none() {
                        return false;
                    }
                } else {
                    return false;
                }
            }
            // 0xFD SIMD prefix: bail to raw for this body to guarantee 100% exactness on all SIMD variants
            _ => return false,
        }
        if p > imm_start {
            local_imms.extend_from_slice(&expr[imm_start..p]);
        }
    }

    opcodes.extend_from_slice(&local_ops);
    imms.extend_from_slice(&local_imms);
    true
}

/// Reconstruct a WASM function body expression from (opcodes, immediates).
fn unsplit_wasm_expr(ops: &[u8], imms: &[u8], op_pos: &mut usize, imm_pos: &mut usize, out: &mut Vec<u8>, target_len: usize) -> bool {
    let start_out = out.len();
    while out.len() - start_out < target_len {
        if *op_pos >= ops.len() {
            return false;
        }
        let op = ops[*op_pos];
        *op_pos += 1;
        out.push(op);

        let copy_leb = |imms: &[u8], ip: &mut usize, out: &mut Vec<u8>, max_b: usize| -> bool {
            let s = *ip;
            if skip_leb(imms, ip, max_b).is_none() {
                return false;
            }
            out.extend_from_slice(&imms[s..*ip]);
            true
        };

        match op {
            0x00 | 0x01 | 0x05 | 0x0B | 0x0F | 0x1A | 0x1B | 0x45..=0xC4 | 0xD1 => {}
            0x02 | 0x03 | 0x04 => {
                if *imm_pos >= imms.len() {
                    return false;
                }
                let b = imms[*imm_pos];
                if b == 0x40 || (b >= 0x6F && b <= 0x7F) {
                    out.push(b);
                    *imm_pos += 1;
                } else if !copy_leb(imms, imm_pos, out, 5) {
                    return false;
                }
            }
            0x0C | 0x0D | 0x10 | 0x20..=0x26 | 0x3F | 0x40 | 0xD0 | 0xD2 => {
                if !copy_leb(imms, imm_pos, out, 5) {
                    return false;
                }
            }
            0x11 | 0x28..=0x3E => {
                if !copy_leb(imms, imm_pos, out, 5) || !copy_leb(imms, imm_pos, out, 5) {
                    return false;
                }
            }
            0x0E => {
                let s = *imm_pos;
                let Some(cnt) = read_u32_leb(imms, imm_pos) else {
                    return false;
                };
                out.extend_from_slice(&imms[s..*imm_pos]);
                for _ in 0..=cnt {
                    if !copy_leb(imms, imm_pos, out, 5) {
                        return false;
                    }
                }
            }
            0x1C => {
                let s = *imm_pos;
                let Some(cnt) = read_u32_leb(imms, imm_pos) else {
                    return false;
                };
                out.extend_from_slice(&imms[s..*imm_pos]);
                if *imm_pos + (cnt as usize) > imms.len() {
                    return false;
                }
                out.extend_from_slice(&imms[*imm_pos..*imm_pos + (cnt as usize)]);
                *imm_pos += cnt as usize;
            }
            0x41 => {
                if !copy_leb(imms, imm_pos, out, 5) {
                    return false;
                }
            }
            0x42 => {
                if !copy_leb(imms, imm_pos, out, 10) {
                    return false;
                }
            }
            0x43 => {
                if *imm_pos + 4 > imms.len() {
                    return false;
                }
                out.extend_from_slice(&imms[*imm_pos..*imm_pos + 4]);
                *imm_pos += 4;
            }
            0x44 => {
                if *imm_pos + 8 > imms.len() {
                    return false;
                }
                out.extend_from_slice(&imms[*imm_pos..*imm_pos + 8]);
                *imm_pos += 8;
            }
            0xFC => {
                let s = *imm_pos;
                let Some(sub) = read_u32_leb(imms, imm_pos) else {
                    return false;
                };
                out.extend_from_slice(&imms[s..*imm_pos]);
                if sub <= 7 {
                } else if sub == 8 || sub == 10 || sub == 12 || sub == 14 {
                    if !copy_leb(imms, imm_pos, out, 5) || !copy_leb(imms, imm_pos, out, 5) {
                        return false;
                    }
                } else if sub == 9 || sub == 11 || sub == 13 || (15..=17).contains(&sub) {
                    if !copy_leb(imms, imm_pos, out, 5) {
                        return false;
                    }
                } else {
                    return false;
                }
            }
            _ => return false,
        }
    }
    out.len() - start_out == target_len
}

#[derive(Debug, Clone)]
pub struct WasmSplit {
    pub opcodes: Vec<u8>,
    pub immediates: Vec<u8>,
    pub other: Vec<u8>,
    pub split_bodies: usize,
    pub total_bodies: usize,
}

/// Reversible WASM structural splitter: extracts Code section (ID 10) into
/// `opcodes` + `immediates`, while storing section framing & non-code sections in `other`.
pub fn wasm_split(data: &[u8]) -> WasmSplit {
    let mut opcodes = Vec::new();
    let mut immediates = Vec::new();
    let mut other = Vec::new();
    let mut split_bodies = 0usize;
    let mut total_bodies = 0usize;

    if data.len() < 8 || &data[0..8] != b"\x00asm\x01\x00\x00\x00" {
        other.push(0); // raw mode
        other.extend_from_slice(data);
        return WasmSplit { opcodes, immediates, other, split_bodies, total_bodies };
    }

    other.push(1); // structured WASM mode
    other.extend_from_slice(&data[0..8]);
    let mut pos = 8usize;

    while pos < data.len() {
        let sec_start = pos;
        let sec_id = data[pos];
        pos += 1;
        let Some(sec_len) = read_u32_leb(data, &mut pos) else {
            // Trailing non-standard bytes: store raw
            other.push(0xFF);
            other.extend_from_slice(&((data.len() - sec_start) as u32).to_le_bytes());
            other.extend_from_slice(&data[sec_start..]);
            break;
        };
        let sec_end = pos + (sec_len as usize);
        if sec_end > data.len() {
            other.push(0xFF);
            other.extend_from_slice(&((data.len() - sec_start) as u32).to_le_bytes());
            other.extend_from_slice(&data[sec_start..]);
            break;
        }

        if sec_id != 10 {
            // Non-code section: store verbatim
            other.push(0xFE);
            other.extend_from_slice(&((sec_end - sec_start) as u32).to_le_bytes());
            other.extend_from_slice(&data[sec_start..sec_end]);
            pos = sec_end;
            continue;
        }

        // Code section (ID 10): store section header bytes verbatim, then split each function body
        other.push(10);
        let hdr_len = pos - sec_start;
        other.push(hdr_len as u8);
        other.extend_from_slice(&data[sec_start..pos]);

        let mut cp = pos;
        let cnt_start = cp;
        let Some(func_cnt) = read_u32_leb(data, &mut cp) else {
            other.push(0xFF);
            other.extend_from_slice(&((sec_end - pos) as u32).to_le_bytes());
            other.extend_from_slice(&data[pos..sec_end]);
            pos = sec_end;
            continue;
        };
        // Store func_cnt LEB bytes verbatim
        other.push((cp - cnt_start) as u8);
        other.extend_from_slice(&data[cnt_start..cp]);
        other.extend_from_slice(&func_cnt.to_le_bytes());

        let mut ok_all = true;
        for _ in 0..func_cnt {
            total_bodies += 1;
            let b_start = cp;
            let Some(body_size) = read_u32_leb(data, &mut cp) else {
                ok_all = false;
                break;
            };
            let body_end = cp + (body_size as usize);
            if body_end > sec_end {
                ok_all = false;
                break;
            }
            // Parse local declarations
            let mut lp = cp;
            let mut locals_ok = false;
            if let Some(local_decl_cnt) = read_u32_leb(data, &mut lp) {
                locals_ok = true;
                for _ in 0..local_decl_cnt {
                    if skip_leb(data, &mut lp, 5).is_none() || lp >= body_end {
                        locals_ok = false;
                        break;
                    }
                    lp += 1; // valtype
                }
            }
            let expr = if locals_ok && lp <= body_end { &data[lp..body_end] } else { &[] };
            let ops_before = opcodes.len();
            let imms_before = immediates.len();
            if locals_ok && !expr.is_empty() && split_wasm_expr(expr, &mut opcodes, &mut immediates) {
                // Flag 1 = split body: store [body_size_leb + locals] verbatim + expr_len (u32)
                other.push(1);
                let prefix_len = lp - b_start;
                other.extend_from_slice(&(prefix_len as u32).to_le_bytes());
                other.extend_from_slice(&data[b_start..lp]);
                other.extend_from_slice(&(expr.len() as u32).to_le_bytes());
                split_bodies += 1;
            } else {
                opcodes.truncate(ops_before);
                immediates.truncate(imms_before);
                // Flag 0 = raw body
                other.push(0);
                let raw_len = body_end - b_start;
                other.extend_from_slice(&(raw_len as u32).to_le_bytes());
                other.extend_from_slice(&data[b_start..body_end]);
            }
            cp = body_end;
        }
        if !ok_all && cp < sec_end {
            other.push(2);
            other.extend_from_slice(&((sec_end - cp) as u32).to_le_bytes());
            other.extend_from_slice(&data[cp..sec_end]);
        } else {
            other.push(3); // end of code section marker
        }
        pos = sec_end;
    }

    WasmSplit {
        opcodes,
        immediates,
        other,
        split_bodies,
        total_bodies,
    }
}

pub fn wasm_unsplit(split: &WasmSplit) -> Result<Vec<u8>, String> {
    let o = &split.other;
    if o.is_empty() {
        return Err("Empty wasm split".to_string());
    }
    if o[0] == 0 {
        return Ok(o[1..].to_vec());
    }
    if o.len() < 9 {
        return Err("Truncated wasm split header".to_string());
    }
    let mut out = Vec::new();
    out.extend_from_slice(&o[1..9]);
    let mut p = 9usize;
    let mut op_pos = 0usize;
    let mut imm_pos = 0usize;

    while p < o.len() {
        let tag = o[p];
        p += 1;
        match tag {
            0xFE | 0xFF => {
                if p + 4 > o.len() {
                    return Err("Truncated raw section".to_string());
                }
                let len = u32::from_le_bytes(o[p..p + 4].try_into().unwrap()) as usize;
                p += 4;
                out.extend_from_slice(&o[p..p + len]);
                p += len;
            }
            10 => {
                let hdr_len = o[p] as usize;
                p += 1;
                out.extend_from_slice(&o[p..p + hdr_len]);
                p += hdr_len;
                let cnt_leb_len = o[p] as usize;
                p += 1;
                out.extend_from_slice(&o[p..p + cnt_leb_len]);
                p += cnt_leb_len;
                let func_cnt = u32::from_le_bytes(o[p..p + 4].try_into().unwrap());
                p += 4;
                for _ in 0..func_cnt {
                    let bflag = o[p];
                    p += 1;
                    if bflag == 1 {
                        let prefix_len = u32::from_le_bytes(o[p..p + 4].try_into().unwrap()) as usize;
                        p += 4;
                        out.extend_from_slice(&o[p..p + prefix_len]);
                        p += prefix_len;
                        let expr_len = u32::from_le_bytes(o[p..p + 4].try_into().unwrap()) as usize;
                        p += 4;
                        if !unsplit_wasm_expr(&split.opcodes, &split.immediates, &mut op_pos, &mut imm_pos, &mut out, expr_len) {
                            return Err("Failed to unsplit WASM expr".to_string());
                        }
                    } else if bflag == 0 {
                        let raw_len = u32::from_le_bytes(o[p..p + 4].try_into().unwrap()) as usize;
                        p += 4;
                        out.extend_from_slice(&o[p..p + raw_len]);
                        p += raw_len;
                    } else {
                        return Err(format!("Unexpected body flag {}", bflag));
                    }
                }
                let end_tag = o[p];
                p += 1;
                if end_tag == 2 {
                    let rem = u32::from_le_bytes(o[p..p + 4].try_into().unwrap()) as usize;
                    p += 4;
                    out.extend_from_slice(&o[p..p + rem]);
                    p += rem;
                }
            }
            _ => return Err(format!("Unknown wasm split tag {}", tag)),
        }
    }
    Ok(out)
}

/// Strictly bijective x86/x86_64 BCJ CALL/JMP (E8/E9) filter.
/// Converts relative 32-bit branch offsets to absolute offsets (+(pos+5)) on encode
/// and reverses (-(pos+5)) on decode. Stepping pos += 5 on every E8/E9 guarantees
/// 100% bit-exact invertibility on arbitrary binary data.
pub fn bcj_x86_transform(data: &[u8], is_encoder: bool) -> Vec<u8> {
    let mut buf = data.to_vec();
    let n = buf.len();
    if n < 5 {
        return buf;
    }
    let limit = n - 5;
    let mut pos = 0usize;
    while pos <= limit {
        let b = buf[pos];
        if b == 0xE8 || b == 0xE9 {
            let val = u32::from_le_bytes([buf[pos + 1], buf[pos + 2], buf[pos + 3], buf[pos + 4]]);
            let ip = (pos as u32).wrapping_add(5);
            let out = if is_encoder {
                val.wrapping_add(ip)
            } else {
                val.wrapping_sub(ip)
            };
            let le = out.to_le_bytes();
            buf[pos + 1] = le[0];
            buf[pos + 2] = le[1];
            buf[pos + 3] = le[2];
            buf[pos + 4] = le[3];
            pos += 5;
        } else {
            pos += 1;
        }
    }
    buf
}

/// Reversible 2-byte bytecode even/odd stream de-interleaver.
pub fn bytecode_split(data: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let mut even = Vec::with_capacity((data.len() + 1) / 2);
    let mut odd = Vec::with_capacity(data.len() / 2);
    for (i, &b) in data.iter().enumerate() {
        if (i & 1) == 0 {
            even.push(b);
        } else {
            odd.push(b);
        }
    }
    (even, odd)
}

pub fn bytecode_unsplit(even: &[u8], odd: &[u8]) -> Vec<u8> {
    let total = even.len() + odd.len();
    let mut out = Vec::with_capacity(total);
    let mut ei = 0;
    let mut oi = 0;
    for i in 0..total {
        if (i & 1) == 0 {
            out.push(even[ei]);
            ei += 1;
        } else {
            out.push(odd[oi]);
            oi += 1;
        }
    }
    out
}

#[inline(always)]
pub fn zigzag_encode_i8(v: i8) -> u8 {
    ((v << 1) ^ (v >> 7)) as u8
}

/// Forward 8-tap Q12 causal byte predictor (exact integer parity with CUDA kernel).
pub fn causal_8tap_forward(data: &[u8], weights_q12: &[i16; 8]) -> Vec<u8> {
    let lags = [1usize, 2, 3, 4, 5, 6, 7, 8];
    let mut out = vec![0u8; data.len()];
    for i in 0..data.len() {
        let mut acc: i32 = 2048;
        for k in 0..8 {
            let lag = lags[k];
            if i >= lag {
                acc += (weights_q12[k] as i32) * (data[i - lag] as i32);
            }
        }
        let pred = (acc >> 12).clamp(0, 255) as u8;
        let diff = data[i].wrapping_sub(pred) as i8;
        out[i] = zigzag_encode_i8(diff);
    }
    out
}
