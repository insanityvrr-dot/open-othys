//! The safetensors file format: an 8-byte little-endian header length, a JSON
//! header describing every tensor, then the raw tensor bytes.

use serde_json::{Map, Value};
use std::fs::File;
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

pub const MAX_HEADER: u64 = 100 << 20;

pub fn dtype_size(dtype: &str) -> Option<usize> {
    Some(match dtype {
        "F64" | "I64" | "U64" => 8,
        "F32" | "I32" | "U32" => 4,
        "F16" | "BF16" | "I16" | "U16" => 2,
        "I8" | "U8" | "BOOL" | "F8_E4M3" | "F8_E5M2" => 1,
        _ => return None,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub start: u64,
    pub end: u64,
}

#[derive(Debug)]
pub struct Header {
    pub data_start: u64,
    pub entries: Vec<Entry>,
    pub metadata: Option<Map<String, Value>>,
}

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

pub fn nbytes(dtype: &str, shape: &[usize]) -> io::Result<u64> {
    let size = dtype_size(dtype).ok_or_else(|| bad(format!("unsupported dtype {dtype}")))? as u64;
    shape
        .iter()
        .try_fold(size, |acc, &d| acc.checked_mul(d as u64))
        .ok_or_else(|| bad("tensor size overflows"))
}

/// Read and validate the header of a safetensors file.
pub fn read_header(f: &mut File) -> io::Result<Header> {
    let file_len = f.metadata()?.len();
    let mut len8 = [0u8; 8];
    f.seek(SeekFrom::Start(0))?;
    f.read_exact(&mut len8).map_err(|_| bad("file too short for a safetensors header"))?;
    let hlen = u64::from_le_bytes(len8);
    if hlen > MAX_HEADER || hlen + 8 > file_len {
        return Err(bad("corrupt safetensors header length"));
    }
    let mut buf = vec![0u8; hlen as usize];
    f.read_exact(&mut buf)?;
    let v: Value = serde_json::from_slice(&buf).map_err(|e| bad(format!("bad header JSON: {e}")))?;
    let obj = v.as_object().ok_or_else(|| bad("header is not a JSON object"))?;
    let data_start = 8 + hlen;
    let data_len = file_len - data_start;
    let mut entries = Vec::with_capacity(obj.len());
    let mut metadata = None;
    for (k, info) in obj {
        if k == "__metadata__" {
            metadata = info.as_object().cloned();
            continue;
        }
        let dtype = info["dtype"].as_str().ok_or_else(|| bad(format!("{k}: missing dtype")))?.to_string();
        let shape: Vec<usize> = info["shape"]
            .as_array()
            .ok_or_else(|| bad(format!("{k}: missing shape")))?
            .iter()
            .map(|d| d.as_u64().map(|x| x as usize).ok_or_else(|| bad(format!("{k}: bad shape"))))
            .collect::<io::Result<_>>()?;
        let offs = info["data_offsets"].as_array().ok_or_else(|| bad(format!("{k}: missing data_offsets")))?;
        if offs.len() != 2 {
            return Err(bad(format!("{k}: bad data_offsets")));
        }
        let (start, end) = (
            offs[0].as_u64().ok_or_else(|| bad(format!("{k}: bad offset")))?,
            offs[1].as_u64().ok_or_else(|| bad(format!("{k}: bad offset")))?,
        );
        if end < start || end > data_len || end - start != nbytes(&dtype, &shape)? {
            return Err(bad(format!("{k}: data offsets do not match its dtype and shape")));
        }
        entries.push(Entry { name: k.clone(), dtype, shape, start, end });
    }
    entries.sort_by_key(|e| e.start);
    Ok(Header { data_start, entries, metadata })
}

/// Build the header bytes (length prefix included) for tensors laid out in
/// the given order.
pub fn build_header(layout: &[(String, String, Vec<usize>)], metadata: Option<&Map<String, Value>>) -> io::Result<(Vec<u8>, Vec<u64>)> {
    let mut obj = Map::new();
    if let Some(m) = metadata {
        obj.insert("__metadata__".into(), Value::Object(m.clone()));
    }
    let mut off = 0u64;
    let mut sizes = Vec::with_capacity(layout.len());
    for (name, dtype, shape) in layout {
        if name == "__metadata__" {
            return Err(bad("'__metadata__' is not a valid tensor name"));
        }
        let n = nbytes(dtype, shape)?;
        let mut info = Map::new();
        info.insert("dtype".into(), Value::from(dtype.clone()));
        info.insert("shape".into(), Value::from(shape.clone()));
        info.insert("data_offsets".into(), Value::from(vec![off, off + n]));
        if obj.insert(name.clone(), Value::Object(info)).is_some() {
            return Err(bad(format!("duplicate tensor name '{name}'")));
        }
        sizes.push(n);
        off += n;
    }
    let mut blob = serde_json::to_vec(&Value::Object(obj)).map_err(|e| bad(e.to_string()))?;
    while blob.len() % 8 != 0 {
        blob.push(b' ');
    }
    let mut out = Vec::with_capacity(blob.len() + 8);
    out.extend_from_slice(&(blob.len() as u64).to_le_bytes());
    out.extend_from_slice(&blob);
    Ok((out, sizes))
}

/// Streams a shard to disk: header first, then each tensor as it arrives.
pub struct StreamWriter {
    file: Option<BufWriter<File>>,
    names: Vec<String>,
    sizes: Vec<u64>,
    next: usize,
    pub bytes: u64,
}

impl StreamWriter {
    pub fn create(path: &Path, layout: &[(String, String, Vec<usize>)], metadata: Option<&Map<String, Value>>) -> io::Result<Self> {
        let (head, sizes) = build_header(layout, metadata)?;
        let mut w = BufWriter::with_capacity(8 << 20, File::create(path)?);
        w.write_all(&head)?;
        Ok(StreamWriter {
            file: Some(w),
            names: layout.iter().map(|l| l.0.clone()).collect(),
            sizes,
            next: 0,
            bytes: head.len() as u64,
        })
    }

    pub fn write(&mut self, name: &str, data: &[u8]) -> io::Result<()> {
        let w = self.file.as_mut().ok_or_else(|| bad("writer is closed"))?;
        let want = self.names.get(self.next).ok_or_else(|| bad("all tensors already written"))?;
        if want != name {
            return Err(bad(format!("expected tensor '{want}', got '{name}'")));
        }
        if data.len() as u64 != self.sizes[self.next] {
            return Err(bad(format!("tensor '{name}' has the wrong size")));
        }
        w.write_all(data)?;
        self.bytes += data.len() as u64;
        self.next += 1;
        Ok(())
    }

    pub fn close(&mut self, durable: bool) -> io::Result<u64> {
        if self.next != self.names.len() {
            return Err(bad("not all tensors were written"));
        }
        if let Some(w) = self.file.take() {
            let f = w.into_inner().map_err(|e| e.into_error())?;
            if durable {
                f.sync_all()?;
            }
        }
        Ok(self.bytes)
    }
}

/// Read `entry`'s bytes into `out` (which must be exactly the right size).
pub fn read_into(f: &mut File, data_start: u64, entry: &Entry, out: &mut [u8]) -> io::Result<()> {
    debug_assert_eq!(out.len() as u64, entry.end - entry.start);
    f.seek(SeekFrom::Start(data_start + entry.start))?;
    f.read_exact(out)
}
