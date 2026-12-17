//! Open Sundance core: the parts of the engine that touch the disk.
//!
//! Python keeps the tensors and the maths (MLX or PyTorch); this crate owns the
//! shard file format, crash-safe commits and recovery, read-ahead, and
//! integrity checks.

pub mod prefetch;
pub mod scan;
pub mod st;
pub mod txn;

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyFileNotFoundError, PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyByteArray;
use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};

fn err(e: io::Error) -> PyErr {
    match e.kind() {
        io::ErrorKind::InvalidData | io::ErrorKind::InvalidInput => PyValueError::new_err(e.to_string()),
        io::ErrorKind::NotFound => PyFileNotFoundError::new_err(e.to_string()),
        _ => PyOSError::new_err(e.to_string()),
    }
}

fn parse_meta(meta: Option<&str>) -> PyResult<Option<serde_json::Map<String, serde_json::Value>>> {
    match meta {
        None => Ok(None),
        Some(s) => match serde_json::from_str::<serde_json::Value>(s) {
            Ok(serde_json::Value::Object(m)) => Ok(Some(m)),
            _ => Err(PyValueError::new_err("metadata must be a JSON object of strings")),
        },
    }
}

/// A contiguous byte view of a Python buffer, safe to use without the GIL
/// while the PyBuffer is alive.
struct Bytes {
    ptr: usize,
    len: usize,
}

fn bytes_of(py: Python<'_>, obj: &Bound<'_, PyAny>, what: &str) -> PyResult<(PyBuffer<u8>, Bytes)> {
    let buf = PyBuffer::<u8>::get(obj)
        .map_err(|_| PyValueError::new_err(format!("{what}: expected a byte buffer")))?;
    if !buf.is_c_contiguous() {
        return Err(PyValueError::new_err(format!("{what}: buffer is not contiguous")));
    }
    let b = Bytes { ptr: buf.buf_ptr() as usize, len: buf.len_bytes() };
    let _ = py;
    Ok((buf, b))
}

impl Bytes {
    // SAFETY: the owning PyBuffer keeps the memory alive and pinned.
    unsafe fn slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(self.ptr as *const u8, self.len)
        }
    }
}

/// Write `data` to `path` atomically (temp file, fsync, rename).
#[pyfunction]
#[pyo3(signature = (path, data, sync_parent=false))]
fn atomic_write(py: Python<'_>, path: PathBuf, data: &Bound<'_, PyAny>, sync_parent: bool) -> PyResult<()> {
    let (_keep, b) = bytes_of(py, data, "data")?;
    py.detach(|| txn::atomic_write(&path, unsafe { b.slice() }, sync_parent)).map_err(err)
}

/// Make every staged shard live and write the new manifest, crash-safely.
#[pyfunction]
fn commit(py: Python<'_>, root: PathBuf, dir: PathBuf, names: Vec<String>, manifest_json: String, durable: bool) -> PyResult<()> {
    py.detach(|| txn::commit(&root, &dir, &names, &manifest_json, durable)).map_err(err)
}

/// Delete staged shards that will not be committed.
#[pyfunction]
fn rollback(py: Python<'_>, dir: PathBuf, names: Vec<String>) -> PyResult<()> {
    py.detach(|| txn::rollback(&dir, &names)).map_err(err)
}

/// Repair a model directory after a crash.
#[pyfunction]
fn recover(py: Python<'_>, root: PathBuf, dir: PathBuf) -> PyResult<&'static str> {
    py.detach(|| txn::recover(&root, &dir)).map_err(err)
}

type TensorOut<'py> = (String, String, Vec<usize>, Bound<'py, PyByteArray>);

/// Read a safetensors file. Returns (metadata JSON or None, [(name, dtype,
/// shape, bytearray)]) in file order. With `names`, only those tensors.
#[pyfunction]
#[pyo3(signature = (path, names=None))]
fn load<'py>(py: Python<'py>, path: PathBuf, names: Option<Vec<String>>) -> PyResult<(Option<String>, Vec<TensorOut<'py>>)> {
    let mut f = File::open(&path).map_err(err)?;
    let h = py.detach(|| st::read_header(&mut f)).map_err(err)?;
    let wanted: Vec<&st::Entry> = match &names {
        None => h.entries.iter().collect(),
        Some(ns) => ns
            .iter()
            .map(|n| h.entries.iter().find(|e| &e.name == n).ok_or_else(|| PyValueError::new_err(format!("no tensor '{n}' in {}", path.display()))))
            .collect::<PyResult<_>>()?,
    };
    let mut out = Vec::with_capacity(wanted.len());
    let mut targets = Vec::with_capacity(wanted.len());
    for e in &wanted {
        let ba = PyByteArray::new_with(py, (e.end - e.start) as usize, |_| Ok(()))?;
        // SAFETY: freshly created, exclusively ours until returned.
        let s = unsafe { ba.as_bytes_mut() };
        targets.push((s.as_mut_ptr() as usize, s.len()));
        out.push((e.name.clone(), e.dtype.clone(), e.shape.clone(), ba));
    }
    let start = h.data_start;
    py.detach(|| -> io::Result<()> {
        for (e, (ptr, len)) in wanted.iter().zip(&targets) {
            if *len == 0 {
                continue;
            }
            let dst = unsafe { std::slice::from_raw_parts_mut(*ptr as *mut u8, *len) };
            st::read_into(&mut f, start, e, dst)?;
        }
        Ok(())
    })
    .map_err(err)?;
    let meta = h.metadata.map(|m| serde_json::Value::Object(m).to_string());
    Ok((meta, out))
}

/// Header only: [(name, dtype, shape, nbytes)] in file order.
#[pyfunction]
fn header(py: Python<'_>, path: PathBuf) -> PyResult<Vec<(String, String, Vec<usize>, u64)>> {
    let mut f = File::open(&path).map_err(err)?;
    let h = py.detach(|| st::read_header(&mut f)).map_err(err)?;
    Ok(h.entries.into_iter().map(|e| (e.name, e.dtype, e.shape, e.end - e.start)).collect())
}

/// Write a whole shard: tensors is [(name, dtype, shape, bytes-like)].
/// Returns the file size in bytes.
#[pyfunction]
#[pyo3(signature = (path, tensors, metadata=None, durable=false))]
fn save(py: Python<'_>, path: PathBuf, tensors: Vec<(String, String, Vec<usize>, Bound<'_, PyAny>)>, metadata: Option<&str>, durable: bool) -> PyResult<u64> {
    let meta = parse_meta(metadata)?;
    let mut layout = Vec::with_capacity(tensors.len());
    let mut keep = Vec::with_capacity(tensors.len());
    let mut views = Vec::with_capacity(tensors.len());
    for (name, dtype, shape, obj) in &tensors {
        let (buf, b) = bytes_of(py, obj, name)?;
        layout.push((name.clone(), dtype.clone(), shape.clone()));
        keep.push(buf);
        views.push(b);
    }
    py.detach(|| -> io::Result<u64> {
        let mut w = st::StreamWriter::create(&path, &layout, meta.as_ref())?;
        for ((name, _, _), b) in layout.iter().zip(&views) {
            w.write(name, unsafe { b.slice() })?;
        }
        w.close(durable)
    })
    .map_err(err)
}

/// Streams a shard tensor by tensor, so a shard larger than free memory can
/// be written without ever holding it whole.
#[pyclass(name = "StreamWriter")]
struct PyStreamWriter {
    inner: st::StreamWriter,
}

#[pymethods]
impl PyStreamWriter {
    #[new]
    #[pyo3(signature = (path, layout, metadata=None))]
    fn new(path: PathBuf, layout: Vec<(String, String, Vec<usize>)>, metadata: Option<&str>) -> PyResult<Self> {
        let meta = parse_meta(metadata)?;
        Ok(PyStreamWriter { inner: st::StreamWriter::create(&path, &layout, meta.as_ref()).map_err(err)? })
    }

    fn write(&mut self, py: Python<'_>, name: &str, data: &Bound<'_, PyAny>) -> PyResult<()> {
        let (_keep, b) = bytes_of(py, data, name)?;
        let inner = &mut self.inner;
        py.detach(|| inner.write(name, unsafe { b.slice() })).map_err(err)
    }

    #[pyo3(signature = (durable=false))]
    fn close(&mut self, py: Python<'_>, durable: bool) -> PyResult<u64> {
        let inner = &mut self.inner;
        py.detach(|| inner.close(durable)).map_err(err)
    }
}

/// Background read-ahead into the OS page cache.
#[pyclass(name = "Prefetcher")]
struct PyPrefetcher {
    inner: prefetch::Prefetcher,
}

#[pymethods]
impl PyPrefetcher {
    #[new]
    #[pyo3(signature = (depth=4))]
    fn new(depth: usize) -> Self {
        PyPrefetcher { inner: prefetch::Prefetcher::new(depth) }
    }

    /// Queue a file to warm; False if the queue was full.
    fn submit(&self, path: String) -> bool {
        self.inner.submit(path)
    }
}

/// (tensor count, [(name, non-finite values)]) for one shard.
#[pyfunction]
fn nonfinite(py: Python<'_>, path: PathBuf) -> PyResult<(usize, Vec<(String, u64)>)> {
    py.detach(|| scan::nonfinite(Path::new(&path))).map_err(err)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(atomic_write, m)?)?;
    m.add_function(wrap_pyfunction!(commit, m)?)?;
    m.add_function(wrap_pyfunction!(rollback, m)?)?;
    m.add_function(wrap_pyfunction!(recover, m)?)?;
    m.add_function(wrap_pyfunction!(load, m)?)?;
    m.add_function(wrap_pyfunction!(header, m)?)?;
    m.add_function(wrap_pyfunction!(save, m)?)?;
    m.add_function(wrap_pyfunction!(nonfinite, m)?)?;
    m.add_class::<PyStreamWriter>()?;
    m.add_class::<PyPrefetcher>()?;
    Ok(())
}

#[cfg(test)]
mod tests;
