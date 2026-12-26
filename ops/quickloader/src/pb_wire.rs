//! Exact Page Bundle v1 binary wire codec (bit-exact with powerMouse
//! `rust/stomp-edge/src/wire.rs` and `src/edgeBundleWire.ts`), extended with
//! `ENCODING_NCOMP = 3` for NCW1/NCOMP1 per-entry compression before the XOR mask.

use std::io::{Read, Write};

use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use kr_ncomp::{decode_single_file, encode_single_file, AssetType, EncodeOptions};

pub const WIRE_VERSION: u8 = 1;
pub const KEY_LEN: usize = 16;
pub const RESP_XOR_MASK: u8 = 0x5A;
pub const MAX_DECODED_ENTRY_BYTES: usize = 32 * 1024 * 1024;
pub const MIN_COMPRESS_BYTES: usize = 256;

pub const FLAG_JS: u8 = 1 << 0;
pub const FLAG_CSS: u8 = 1 << 1;
pub const FLAG_FONTS: u8 = 1 << 2;
pub const FLAG_ICONS: u8 = 1 << 3;
pub const FLAG_SCOPE_CSS: u8 = 1 << 4;
pub const FLAG_SSR: u8 = 1 << 5;
pub const FLAG_BROTLI: u8 = 1 << 6;
pub const FLAG_GZIP: u8 = 1 << 7;

pub const ENTRY_HTML: u8 = 0x01;
pub const ENTRY_CSS: u8 = 0x02;
pub const ENTRY_JS: u8 = 0x03;
pub const ENTRY_FONT: u8 = 0x04;
pub const ENTRY_ICON: u8 = 0x05;
pub const ENTRY_CACHE_HIT_ACK: u8 = 0x06;
pub const ENTRY_MANIFEST: u8 = 0x07;
pub const ENTRY_DOM_SNAPSHOT: u8 = 0x09;
pub const ENTRY_STATE_HYDRATE: u8 = 0x0A;
pub const ENTRY_WASM_HEAP: u8 = 0x0B;
pub const ENTRY_WS_HANDOFF: u8 = 0x0C;
pub const ENTRY_READY_STATE: u8 = 0x0D;
pub const ENTRY_TRAILER: u8 = 0xFF;

pub const ENCODING_RAW: u8 = 0;
pub const ENCODING_GZIP: u8 = 1;
pub const ENCODING_BROTLI: u8 = 2;
pub const ENCODING_NCOMP: u8 = 3;

pub const FNV1A_64_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
pub const FNV1A_64_PRIME: u64 = 0x0000_0100_0000_01b3;

#[inline]
pub fn fnv1a_64_url(url: &str) -> u64 {
    let mut hash = FNV1A_64_OFFSET_BASIS;
    for &b in url.as_bytes() {
        hash ^= b as u64;
        hash = hash.wrapping_mul(FNV1A_64_PRIME);
    }
    hash
}

#[inline]
pub fn response_key(req_key: &[u8; KEY_LEN]) -> [u8; KEY_LEN] {
    let mut out = [0u8; KEY_LEN];
    for i in 0..KEY_LEN {
        out[i] = req_key[i] ^ RESP_XOR_MASK;
    }
    out
}

#[inline]
pub fn xor_mask_in_place(data: &mut [u8], key: &[u8; KEY_LEN]) {
    for (i, b) in data.iter_mut().enumerate() {
        *b ^= key[i & 15];
    }
}

#[derive(Debug, Clone)]
pub struct PageBundleRequest {
    pub key: [u8; KEY_LEN],
    pub flags: u8,
    pub url: String,
    pub method: String,
    pub headers: Vec<(String, String)>,
    pub cache_hashes: Vec<u64>,
    pub body: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct BundleEntry {
    pub entry_type: u8,
    pub encoding: u8,
    pub status: u16,
    pub url_hash: u64,
    pub final_url: String,
    pub content_type: String,
    pub headers: Vec<(String, String)>,
    pub payload: Vec<u8>,
}

#[derive(Debug, Clone, Copy)]
pub struct TrailerStats {
    pub total_entries: u16,
    pub edge_elapsed_ms: u32,
    pub skipped_cached: u16,
}

pub fn entry_type_name(t: u8) -> &'static str {
    match t {
        ENTRY_HTML => "html",
        ENTRY_CSS => "css",
        ENTRY_JS => "js",
        ENTRY_FONT => "font",
        ENTRY_ICON => "icon",
        ENTRY_CACHE_HIT_ACK => "cache_hit_ack",
        ENTRY_MANIFEST => "manifest",
        ENTRY_DOM_SNAPSHOT => "dom_snapshot",
        ENTRY_STATE_HYDRATE => "state_hydrate",
        ENTRY_WASM_HEAP => "wasm_heap",
        ENTRY_WS_HANDOFF => "ws_handoff",
        ENTRY_READY_STATE => "ready_state",
        ENTRY_TRAILER => "trailer",
        _ => "other",
    }
}

pub fn encoding_name(e: u8) -> &'static str {
    match e {
        ENCODING_RAW => "raw",
        ENCODING_GZIP => "gzip",
        ENCODING_BROTLI => "brotli",
        ENCODING_NCOMP => "ncomp",
        _ => "unknown",
    }
}

pub fn encode_request(req: &PageBundleRequest) -> Vec<u8> {
    let mut plain = Vec::with_capacity(256 + req.url.len() + req.body.len());
    plain.push(WIRE_VERSION);
    plain.push(req.flags);
    plain.extend_from_slice(&(req.url.len() as u16).to_le_bytes());
    plain.extend_from_slice(req.url.as_bytes());
    plain.extend_from_slice(&(req.method.len() as u16).to_le_bytes());
    plain.extend_from_slice(req.method.as_bytes());
    plain.extend_from_slice(&(req.headers.len() as u16).to_le_bytes());
    for (k, v) in &req.headers {
        plain.extend_from_slice(&(k.len() as u16).to_le_bytes());
        plain.extend_from_slice(k.as_bytes());
        plain.extend_from_slice(&(v.len() as u16).to_le_bytes());
        plain.extend_from_slice(v.as_bytes());
    }
    plain.extend_from_slice(&(req.cache_hashes.len() as u16).to_le_bytes());
    for &h in &req.cache_hashes {
        plain.extend_from_slice(&h.to_le_bytes());
    }
    plain.extend_from_slice(&(req.body.len() as u32).to_le_bytes());
    plain.extend_from_slice(&req.body);

    xor_mask_in_place(&mut plain, &req.key);
    let mut out = Vec::with_capacity(KEY_LEN + plain.len());
    out.extend_from_slice(&req.key);
    out.extend_from_slice(&plain);
    out
}

pub fn decode_request(buf: &[u8]) -> Result<PageBundleRequest, String> {
    if buf.len() < KEY_LEN + 2 {
        return Err("truncated request".into());
    }
    let mut key = [0u8; KEY_LEN];
    key.copy_from_slice(&buf[..KEY_LEN]);
    let mut plain = buf[KEY_LEN..].to_vec();
    xor_mask_in_place(&mut plain, &key);

    let mut pos = 0usize;
    let read_u8 = |p: &mut usize| -> Result<u8, String> {
        if *p + 1 > plain.len() {
            return Err("truncated u8".into());
        }
        let v = plain[*p];
        *p += 1;
        Ok(v)
    };
    let read_u16 = |p: &mut usize| -> Result<u16, String> {
        if *p + 2 > plain.len() {
            return Err("truncated u16".into());
        }
        let v = u16::from_le_bytes([plain[*p], plain[*p + 1]]);
        *p += 2;
        Ok(v)
    };
    let read_u32 = |p: &mut usize| -> Result<u32, String> {
        if *p + 4 > plain.len() {
            return Err("truncated u32".into());
        }
        let v = u32::from_le_bytes([plain[*p], plain[*p + 1], plain[*p + 2], plain[*p + 3]]);
        *p += 4;
        Ok(v)
    };
    let read_u64 = |p: &mut usize| -> Result<u64, String> {
        if *p + 8 > plain.len() {
            return Err("truncated u64".into());
        }
        let mut a = [0u8; 8];
        a.copy_from_slice(&plain[*p..*p + 8]);
        *p += 8;
        Ok(u64::from_le_bytes(a))
    };
    let read_str = |p: &mut usize, n: usize| -> Result<String, String> {
        if *p + n > plain.len() {
            return Err("truncated str".into());
        }
        let s = String::from_utf8(plain[*p..*p + n].to_vec()).map_err(|_| "invalid utf8")?;
        *p += n;
        Ok(s)
    };

    let ver = read_u8(&mut pos)?;
    if ver != WIRE_VERSION {
        return Err(format!("unsupported wire version {ver}"));
    }
    let flags = read_u8(&mut pos)?;
    let url_len = read_u16(&mut pos)? as usize;
    let url = read_str(&mut pos, url_len)?;
    let method_len = read_u16(&mut pos)? as usize;
    let method = read_str(&mut pos, method_len)?;
    let hdr_cnt = read_u16(&mut pos)? as usize;
    let mut headers = Vec::with_capacity(hdr_cnt);
    for _ in 0..hdr_cnt {
        let kl = read_u16(&mut pos)? as usize;
        let k = read_str(&mut pos, kl)?;
        let vl = read_u16(&mut pos)? as usize;
        let v = read_str(&mut pos, vl)?;
        headers.push((k, v));
    }
    let cache_cnt = read_u16(&mut pos)? as usize;
    let mut cache_hashes = Vec::with_capacity(cache_cnt);
    for _ in 0..cache_cnt {
        cache_hashes.push(read_u64(&mut pos)?);
    }
    let body_len = read_u32(&mut pos)? as usize;
    if pos + body_len > plain.len() {
        return Err("truncated body".into());
    }
    let body = plain[pos..pos + body_len].to_vec();
    Ok(PageBundleRequest {
        key,
        flags,
        url,
        method,
        headers,
        cache_hashes,
        body,
    })
}

pub fn encode_response_frame(entry: &BundleEntry, resp_key: &[u8; KEY_LEN]) -> Vec<u8> {
    let mut frame = Vec::with_capacity(64 + entry.final_url.len() + entry.payload.len());
    frame.push(entry.entry_type);
    frame.push(entry.encoding);
    frame.extend_from_slice(&entry.status.to_le_bytes());
    frame.extend_from_slice(&entry.url_hash.to_le_bytes());
    frame.extend_from_slice(&(entry.final_url.len() as u16).to_le_bytes());
    frame.extend_from_slice(entry.final_url.as_bytes());
    frame.extend_from_slice(&(entry.content_type.len() as u16).to_le_bytes());
    frame.extend_from_slice(entry.content_type.as_bytes());
    frame.extend_from_slice(&(entry.headers.len() as u16).to_le_bytes());
    for (k, v) in &entry.headers {
        frame.extend_from_slice(&(k.len() as u16).to_le_bytes());
        frame.extend_from_slice(k.as_bytes());
        frame.extend_from_slice(&(v.len() as u16).to_le_bytes());
        frame.extend_from_slice(v.as_bytes());
    }
    frame.extend_from_slice(&(entry.payload.len() as u32).to_le_bytes());
    frame.extend_from_slice(&entry.payload);

    xor_mask_in_place(&mut frame, resp_key);
    let mut out = Vec::with_capacity(4 + frame.len());
    out.extend_from_slice(&(frame.len() as u32).to_le_bytes());
    out.extend_from_slice(&frame);
    out
}

pub fn decode_response_frames(
    stream: &[u8],
    resp_key: &[u8; KEY_LEN],
) -> Result<Vec<BundleEntry>, String> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < stream.len() {
        if pos + 4 > stream.len() {
            return Err("truncated frame length".into());
        }
        let flen = u32::from_le_bytes([
            stream[pos],
            stream[pos + 1],
            stream[pos + 2],
            stream[pos + 3],
        ]) as usize;
        pos += 4;
        if pos + flen > stream.len() {
            return Err(format!("truncated frame body: need {flen}, have {}", stream.len() - pos));
        }
        let mut frame = stream[pos..pos + flen].to_vec();
        pos += flen;
        xor_mask_in_place(&mut frame, resp_key);

        let mut p = 0usize;
        let ru8 = |p: &mut usize| -> Result<u8, String> {
            if *p + 1 > frame.len() {
                return Err("frame truncated u8".into());
            }
            let v = frame[*p];
            *p += 1;
            Ok(v)
        };
        let ru16 = |p: &mut usize| -> Result<u16, String> {
            if *p + 2 > frame.len() {
                return Err("frame truncated u16".into());
            }
            let v = u16::from_le_bytes([frame[*p], frame[*p + 1]]);
            *p += 2;
            Ok(v)
        };
        let ru32 = |p: &mut usize| -> Result<u32, String> {
            if *p + 4 > frame.len() {
                return Err("frame truncated u32".into());
            }
            let v = u32::from_le_bytes([frame[*p], frame[*p + 1], frame[*p + 2], frame[*p + 3]]);
            *p += 4;
            Ok(v)
        };
        let ru64 = |p: &mut usize| -> Result<u64, String> {
            if *p + 8 > frame.len() {
                return Err("frame truncated u64".into());
            }
            let mut a = [0u8; 8];
            a.copy_from_slice(&frame[*p..*p + 8]);
            *p += 8;
            Ok(u64::from_le_bytes(a))
        };
        let rstr = |p: &mut usize, n: usize| -> Result<String, String> {
            if *p + n > frame.len() {
                return Err("frame truncated str".into());
            }
            let s = String::from_utf8(frame[*p..*p + n].to_vec()).map_err(|_| "frame utf8")?;
            *p += n;
            Ok(s)
        };

        let entry_type = ru8(&mut p)?;
        let encoding = ru8(&mut p)?;
        let status = ru16(&mut p)?;
        let url_hash = ru64(&mut p)?;
        let ul = ru16(&mut p)? as usize;
        let final_url = rstr(&mut p, ul)?;
        let ctl = ru16(&mut p)? as usize;
        let content_type = rstr(&mut p, ctl)?;
        let hc = ru16(&mut p)? as usize;
        let mut headers = Vec::with_capacity(hc);
        for _ in 0..hc {
            let kl = ru16(&mut p)? as usize;
            let k = rstr(&mut p, kl)?;
            let vl = ru16(&mut p)? as usize;
            let v = rstr(&mut p, vl)?;
            headers.push((k, v));
        }
        let pl = ru32(&mut p)? as usize;
        if p + pl > frame.len() {
            return Err("frame truncated payload".into());
        }
        let payload = frame[p..p + pl].to_vec();
        out.push(BundleEntry {
            entry_type,
            encoding,
            status,
            url_hash,
            final_url,
            content_type,
            headers,
            payload,
        });
    }
    Ok(out)
}

pub fn decode_trailer(entry: &BundleEntry) -> Option<TrailerStats> {
    if entry.entry_type != ENTRY_TRAILER || entry.payload.len() < 8 {
        return None;
    }
    let total_entries = u16::from_le_bytes([entry.payload[0], entry.payload[1]]);
    let edge_elapsed_ms = u32::from_le_bytes([
        entry.payload[2],
        entry.payload[3],
        entry.payload[4],
        entry.payload[5],
    ]);
    let skipped_cached = u16::from_le_bytes([entry.payload[6], entry.payload[7]]);
    Some(TrailerStats {
        total_entries,
        edge_elapsed_ms,
        skipped_cached,
    })
}

pub fn encode_trailer(stats: TrailerStats) -> BundleEntry {
    let mut payload = Vec::with_capacity(8);
    payload.extend_from_slice(&stats.total_entries.to_le_bytes());
    payload.extend_from_slice(&stats.edge_elapsed_ms.to_le_bytes());
    payload.extend_from_slice(&stats.skipped_cached.to_le_bytes());
    BundleEntry {
        entry_type: ENTRY_TRAILER,
        encoding: ENCODING_RAW,
        status: 200,
        url_hash: 0,
        final_url: String::new(),
        content_type: String::new(),
        headers: Vec::new(),
        payload,
    }
}

pub fn looks_precompressed(head: &[u8]) -> bool {
    if head.len() < 4 {
        return false;
    }
    head.starts_with(b"wOF2")
        || head.starts_with(b"wOFF")
        || head.starts_with(&[0x89, b'P', b'N', b'G'])
        || head.starts_with(&[0xFF, 0xD8, 0xFF])
        || head.starts_with(b"GIF8")
        || (head.len() >= 12 && &head[0..4] == b"RIFF" && &head[8..12] == b"WEBP")
        || head.starts_with(&[0x1F, 0x8B])
        || head.starts_with(b"PK\x03\x04")
        || head.starts_with(b"OggS")
        || (head.len() >= 8 && &head[4..8] == b"ftyp")
}

pub fn is_text_entry(entry_type: u8) -> bool {
    matches!(
        entry_type,
        ENTRY_HTML | ENTRY_CSS | ENTRY_JS | ENTRY_DOM_SNAPSHOT | ENTRY_STATE_HYDRATE
    )
}

pub fn classify_asset_type(entry: &BundleEntry) -> AssetType {
    let ct = entry.content_type.to_ascii_lowercase();
    let url = entry.final_url.to_ascii_lowercase();
    if entry.entry_type == ENTRY_CSS || ct.contains("text/css") || url.ends_with(".css") {
        AssetType::StyleCss
    } else if ct.contains("svg") || url.ends_with(".svg") {
        AssetType::IconSvg
    } else if ct.contains("json") || url.ends_with(".json") || entry.entry_type == ENTRY_STATE_HYDRATE {
        AssetType::MapJson
    } else if ct.contains("png") || entry.payload.starts_with(&[0x89, b'P', b'N', b'G']) {
        AssetType::PngExact
    } else if ct.contains("wasm") || url.ends_with(".wasm") || entry.entry_type == ENTRY_WASM_HEAP {
        AssetType::WasmBin
    } else if ct.contains("ttf") || url.ends_with(".ttf") {
        AssetType::FontTtf
    } else {
        AssetType::Generic
    }
}

pub fn brotli_compress(data: &[u8], quality: u32) -> Vec<u8> {
    let lgwin = data
        .len()
        .max(1)
        .next_power_of_two()
        .trailing_zeros()
        .clamp(10, 22);
    let mut out = Vec::with_capacity(data.len() / 3 + 64);
    {
        let mut w = brotli::CompressorWriter::new(&mut out, 32 * 1024, quality.clamp(0, 11), lgwin);
        let _ = w.write_all(data);
        let _ = w.flush();
    }
    out
}

pub fn gzip_compress(data: &[u8], level: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() / 3 + 64);
    let mut w = GzEncoder::new(&mut out, Compression::new(level.clamp(1, 9)));
    let _ = w.write_all(data);
    let _ = w.finish();
    out
}

fn read_capped<R: Read>(mut reader: R, cap: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut limited = reader.by_ref().take(cap as u64 + 1);
    limited.read_to_end(&mut out).map_err(|e| format!("decompress io: {e}"))?;
    if out.len() > cap {
        return Err("decoded entry exceeds 32 MiB cap".into());
    }
    Ok(out)
}

pub fn decompress_entry(entry: &BundleEntry) -> Result<BundleEntry, String> {
    let payload = match entry.encoding {
        ENCODING_RAW => return Ok(entry.clone()),
        ENCODING_GZIP => read_capped(GzDecoder::new(&entry.payload[..]), MAX_DECODED_ENTRY_BYTES)?,
        ENCODING_BROTLI => read_capped(
            brotli_decompressor::Decompressor::new(&entry.payload[..], 32 * 1024),
            MAX_DECODED_ENTRY_BYTES,
        )?,
        ENCODING_NCOMP => {
            let dec = decode_single_file(&entry.payload, None)?;
            if dec.len() > MAX_DECODED_ENTRY_BYTES {
                return Err("ncomp entry exceeds 32 MiB cap".into());
            }
            dec
        }
        other => return Err(format!("unsupported encoding {other}")),
    };
    Ok(BundleEntry {
        entry_type: entry.entry_type,
        encoding: ENCODING_RAW,
        status: entry.status,
        url_hash: entry.url_hash,
        final_url: entry.final_url.clone(),
        content_type: entry.content_type.clone(),
        headers: entry.headers.clone(),
        payload,
    })
}

/// Compress a raw `BundleEntry` using `kr-ncomp` (`ENCODING_NCOMP = 3`) before
/// XOR masking. Returns `None` if the entry should pass through untouched
/// (small, non-compressible type, already precompressed, or < min saving).
pub fn compress_entry_ncomp(entry: &BundleEntry, quality: u32) -> Option<BundleEntry> {
    if entry.encoding != ENCODING_RAW || entry.payload.len() < MIN_COMPRESS_BYTES {
        return None;
    }
    let text = is_text_entry(entry.entry_type);
    if !text && !matches!(entry.entry_type, ENTRY_FONT | ENTRY_ICON) {
        return None;
    }
    if looks_precompressed(&entry.payload) {
        return None;
    }
    let asset_type = classify_asset_type(entry);
    let opts = EncodeOptions {
        quality: quality.clamp(1, 11),
        block_size: 4 * 1024 * 1024,
        weights: None,
        embed_weights: false,
    };
    let packed = encode_single_file(&entry.final_url, &entry.payload, asset_type, &opts);
    let min_saving_pct = if text { 5 } else { 10 };
    if packed.len() * 100 > entry.payload.len() * (100 - min_saving_pct) {
        return None;
    }
    Some(BundleEntry {
        entry_type: entry.entry_type,
        encoding: ENCODING_NCOMP,
        status: entry.status,
        url_hash: entry.url_hash,
        final_url: entry.final_url.clone(),
        content_type: entry.content_type.clone(),
        headers: entry.headers.clone(),
        payload: packed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use kr_ncomp::LearnedWeights;

    #[test]
    fn pb_encoding_ncomp_handles_legacy_188b_and_extended_tlv_with_unknown_skip() {
        // 1. Legacy 188 B NCW1 blob (real v2 blob on disk, or default 188 B)
        let legacy_blob = std::fs::read("/home/dev/src/krunkbots/ops/ncomp_gpu/ncomp_ncw1_v2.ncw1")
            .unwrap_or_else(|_| LearnedWeights::default().to_bytes());
        assert_eq!(legacy_blob.len(), 188, "legacy NCW1 base must be 188 B");
        let w_legacy = LearnedWeights::from_bytes(&legacy_blob).expect("parse legacy 188 B NCW1");

        // 2. Extended TLV NCW1 blob: set NCW1_FLAG_EXTENDED (bit 0) + recompute base CRC32 +
        //    append an unknown "FUTR" TLV section (magic[4] + flags[2] + len[4] + payload + crc32[4])
        let mut ext_blob = legacy_blob.clone();
        let flags = u16::from_le_bytes([ext_blob[6], ext_blob[7]]) | 1u16;
        ext_blob[6..8].copy_from_slice(&flags.to_le_bytes());
        let base_crc = crc32fast::hash(&ext_blob[..184]);
        ext_blob[184..188].copy_from_slice(&base_crc.to_le_bytes());
        let futr_payload = b"future-tlv-payload-v99";
        let mut tlv = Vec::new();
        tlv.extend_from_slice(b"FUTR");
        tlv.extend_from_slice(&0u16.to_le_bytes());
        tlv.extend_from_slice(&(futr_payload.len() as u32).to_le_bytes());
        tlv.extend_from_slice(futr_payload);
        let tlv_crc = crc32fast::hash(&tlv);
        ext_blob.extend_from_slice(&tlv);
        ext_blob.extend_from_slice(&tlv_crc.to_le_bytes());
        assert!(ext_blob.len() > 188);
        let w_ext = LearnedWeights::from_bytes(&ext_blob)
            .expect("parse extended TLV NCW1 and skip unknown FUTR section");

        // 3. Page Bundle v1 wire round-trip with ENCODING_NCOMP = 3
        let sample_css = b"body{margin:0;padding:0;color:#fff;background:#111;} .btn{display:flex;}\n".repeat(40);
        let raw_entry = BundleEntry {
            entry_type: ENTRY_CSS,
            encoding: ENCODING_RAW,
            status: 200,
            url_hash: fnv1a_64_url("https://example.com/main.css"),
            final_url: "https://example.com/main.css".into(),
            content_type: "text/css".into(),
            headers: Vec::new(),
            payload: sample_css.clone(),
        };
        let packed = compress_entry_ncomp(&raw_entry, 9).expect("ncomp compresses CSS");
        assert_eq!(packed.encoding, ENCODING_NCOMP);
        assert!(packed.payload.len() < sample_css.len());

        // Frame -> XOR mask -> decode_response_frames -> decompress_entry (legacy & extended weights)
        let key = [0x42u8; KEY_LEN];
        let rkey = response_key(&key);
        let framed = encode_response_frame(&packed, &rkey);
        let decoded_frames = decode_response_frames(&framed, &rkey).expect("decode PB frame");
        assert_eq!(decoded_frames.len(), 1);
        assert_eq!(decoded_frames[0].encoding, ENCODING_NCOMP);
        let restored = decompress_entry(&decoded_frames[0]).expect("decompress ENCODING_NCOMP");
        assert_eq!(restored.payload, sample_css);
        assert_eq!(
            decode_single_file(&decoded_frames[0].payload, Some(&w_legacy)).unwrap(),
            sample_css
        );
        assert_eq!(
            decode_single_file(&decoded_frames[0].payload, Some(&w_ext)).unwrap(),
            sample_css
        );
    }
}
