//! Integrity scan: count non-finite values (NaN/Inf) in a shard's float tensors
//! without loading them into a framework.

use crate::st;
use std::fs::File;
use std::io;
use std::path::Path;

fn bad_f32(b: &[u8]) -> u64 {
    b.chunks_exact(4).filter(|c| !f32::from_le_bytes([c[0], c[1], c[2], c[3]]).is_finite()).count() as u64
}
fn bad_f64(b: &[u8]) -> u64 {
    b.chunks_exact(8).filter(|c| !f64::from_le_bytes(<[u8; 8]>::try_from(*c).unwrap()).is_finite()).count() as u64
}
// IEEE half and bfloat16: non-finite when every exponent bit is set.
fn bad_f16(b: &[u8]) -> u64 {
    b.chunks_exact(2).filter(|c| u16::from_le_bytes([c[0], c[1]]) & 0x7C00 == 0x7C00).count() as u64
}
fn bad_bf16(b: &[u8]) -> u64 {
    b.chunks_exact(2).filter(|c| u16::from_le_bytes([c[0], c[1]]) & 0x7F80 == 0x7F80).count() as u64
}

/// Returns (name, non-finite count) for every float tensor with at least one.
pub fn nonfinite(path: &Path) -> io::Result<(usize, Vec<(String, u64)>)> {
    let mut f = File::open(path)?;
    let h = st::read_header(&mut f)?;
    let mut out = Vec::new();
    let mut buf = Vec::new();
    for e in &h.entries {
        let check: fn(&[u8]) -> u64 = match e.dtype.as_str() {
            "F32" => bad_f32,
            "F64" => bad_f64,
            "F16" => bad_f16,
            "BF16" => bad_bf16,
            _ => continue,
        };
        buf.resize((e.end - e.start) as usize, 0);
        st::read_into(&mut f, h.data_start, e, &mut buf)?;
        let n = check(&buf);
        if n > 0 {
            out.push((e.name.clone(), n));
        }
    }
    Ok((h.entries.len(), out))
}
