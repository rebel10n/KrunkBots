//! Lossless 512-token vocabulary (`0..255` raw byte fallback + `256..511` top 256 multi-byte
//! AST/opcode/BPE tokens) with deterministic greedy longest-match encoding and exact detokenization.

use std::collections::HashMap;

pub const VOCAB_SIZE: usize = 512;
pub const EXTRA_TOKENS: usize = 256;
pub const MAX_TOK_LEN: usize = 8;

#[derive(Debug, Clone)]
pub struct Vocab512 {
    /// 256 extra multi-byte tokens (IDs 256..511), each 2..=8 bytes.
    pub extra: Vec<Vec<u8>>,
    /// Index by first byte for fast O(k) greedy longest-match tokenization.
    by_first: [Vec<(u16, usize)>; 256],
}

impl Vocab512 {
    /// Learn top 256 multi-byte tokens (lengths 2..=8) ranked by bytes saved `(len - 1) * count`
    /// from a slice of training byte buffers (never touching held-out data).
    pub fn learn_from_corpus(buffers: &[&[u8]]) -> Self {
        let mut freq: HashMap<Vec<u8>, u64> = HashMap::with_capacity(65536);
        for &buf in buffers {
            let n = buf.len();
            // Sample frequent 2, 3, 4, 6-byte n-grams across web AST + binary opcode streams
            for len in [2usize, 3, 4, 6] {
                if n < len {
                    continue;
                }
                let step = if len == 2 { 2 } else { 3 };
                let mut i = 0usize;
                while i + len <= n {
                    let sl = &buf[i..i + len];
                    *freq.entry(sl.to_vec()).or_insert(0) += 1;
                    i += step;
                }
            }
        }
        let mut ranked: Vec<(u64, Vec<u8>)> = freq
            .into_iter()
            .filter(|(_, c)| *c >= 4)
            .map(|(tok, c)| (c.saturating_mul((tok.len() - 1) as u64), tok))
            .collect();
        ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let mut extra: Vec<Vec<u8>> = Vec::with_capacity(EXTRA_TOKENS);
        for (_, tok) in ranked {
            if extra.len() >= EXTRA_TOKENS {
                break;
            }
            extra.push(tok);
        }
        // Pad if needed (should never happen on real corpus)
        while extra.len() < EXTRA_TOKENS {
            let k = extra.len() as u8;
            extra.push(vec![k, k]);
        }
        Self::from_extra(extra)
    }

    pub fn from_extra(extra: Vec<Vec<u8>>) -> Self {
        assert_eq!(extra.len(), EXTRA_TOKENS);
        let mut by_first: [Vec<(u16, usize)>; 256] = std::array::from_fn(|_| Vec::new());
        for (idx, tok) in extra.iter().enumerate() {
            if !tok.is_empty() {
                by_first[tok[0] as usize].push(((256 + idx) as u16, idx));
            }
        }
        // Sort each bucket descending by token length for greedy longest-match
        for bucket in &mut by_first {
            bucket.sort_by(|a, b| extra[b.1].len().cmp(&extra[a.1].len()).then_with(|| a.0.cmp(&b.0)));
        }
        Self { extra, by_first }
    }

    /// 100% lossless greedy longest-match tokenization into `u16` IDs in `0..512`.
    pub fn encode(&self, input: &[u8]) -> Vec<u16> {
        let mut out = Vec::with_capacity(input.len() / 2 + 16);
        let mut i = 0usize;
        let n = input.len();
        while i < n {
            let b = input[i];
            let mut matched = None;
            for &(tid, idx) in &self.by_first[b as usize] {
                let pat = &self.extra[idx];
                if i + pat.len() <= n && &input[i..i + pat.len()] == pat.as_slice() {
                    matched = Some((tid, pat.len()));
                    break;
                }
            }
            if let Some((tid, len)) = matched {
                out.push(tid);
                i += len;
            } else {
                out.push(b as u16);
                i += 1;
            }
        }
        out
    }

    /// 100% exact detokenization back to original bytes.
    pub fn decode(&self, tokens: &[u16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(tokens.len() * 2);
        for &tid in tokens {
            if tid < 256 {
                out.push(tid as u8);
            } else {
                let idx = (tid as usize) - 256;
                out.extend_from_slice(&self.extra[idx]);
            }
        }
        out
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(1280);
        out.extend_from_slice(&(EXTRA_TOKENS as u16).to_le_bytes());
        for tok in &self.extra {
            out.push(tok.len() as u8);
            out.extend_from_slice(tok);
        }
        out
    }

    pub fn from_bytes(data: &[u8]) -> Result<(Self, usize), String> {
        if data.len() < 2 {
            return Err("truncated vocab".to_string());
        }
        let cnt = u16::from_le_bytes([data[0], data[1]]) as usize;
        if cnt != EXTRA_TOKENS {
            return Err(format!("bad vocab extra count {}", cnt));
        }
        let mut pos = 2usize;
        let mut extra = Vec::with_capacity(EXTRA_TOKENS);
        for _ in 0..EXTRA_TOKENS {
            if pos >= data.len() {
                return Err("truncated vocab len".to_string());
            }
            let len = data[pos] as usize;
            pos += 1;
            if pos + len > data.len() {
                return Err("truncated vocab bytes".to_string());
            }
            extra.push(data[pos..pos + len].to_vec());
            pos += len;
        }
        Ok((Self::from_extra(extra), pos))
    }
}
