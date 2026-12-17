//! Unit tests for the disk layer (run with `cargo test --no-default-features`).

use crate::{scan, st, txn};
use std::fs::{self, File};
use std::path::Path;

fn layout() -> Vec<(String, String, Vec<usize>)> {
    vec![
        ("w".into(), "F32".into(), vec![2, 3]),
        ("h".into(), "BF16".into(), vec![4]),
        ("s".into(), "I64".into(), vec![]),
        ("e".into(), "F16".into(), vec![0, 5]),
    ]
}

fn write_shard(path: &Path, w: &[f32], h: &[u16], s: i64) {
    let mut sw = st::StreamWriter::create(path, &layout(), None).unwrap();
    sw.write("w", &w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()).unwrap();
    sw.write("h", &h.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()).unwrap();
    sw.write("s", &s.to_le_bytes()).unwrap();
    sw.write("e", &[]).unwrap();
    sw.close(true).unwrap();
}

#[test]
fn round_trip_keeps_every_byte() {
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("a.safetensors");
    let w = [1.0f32, -2.5, 3.25, 0.0, 7.0, 1e-8];
    write_shard(&p, &w, &[1, 2, 3, 0xFFFF], -42);
    let mut f = File::open(&p).unwrap();
    let h = st::read_header(&mut f).unwrap();
    assert_eq!(h.data_start % 8, 0, "header is padded to 8 bytes");
    let names: Vec<_> = h.entries.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(names, ["w", "h", "s", "e"], "file order is the write order");
    let mut buf = vec![0u8; 24];
    st::read_into(&mut f, h.data_start, &h.entries[0], &mut buf).unwrap();
    let back: Vec<f32> = buf.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(back, w);
    assert_eq!(h.entries[2].shape, Vec::<usize>::new());
    assert_eq!(h.entries[3].end - h.entries[3].start, 0);
}

#[test]
fn writer_rejects_wrong_order_size_and_early_close() {
    let d = tempfile::tempdir().unwrap();
    let mut sw = st::StreamWriter::create(&d.path().join("x.safetensors"), &layout(), None).unwrap();
    assert!(sw.write("h", &[0; 8]).is_err(), "out of order");
    assert!(sw.write("w", &[0; 4]).is_err(), "wrong size");
    sw.write("w", &[0; 24]).unwrap();
    assert!(sw.close(false).is_err(), "closed before all tensors were written");
}

#[test]
fn corrupt_headers_are_refused() {
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("bad.safetensors");
    // offsets that run past the end of the file
    let hdr = br#"{"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#;
    let mut v = (hdr.len() as u64).to_le_bytes().to_vec();
    v.extend_from_slice(hdr);
    v.extend_from_slice(&[0u8; 8]);
    fs::write(&p, &v).unwrap();
    assert!(st::read_header(&mut File::open(&p).unwrap()).is_err());
    // a header length larger than the file
    fs::write(&p, 1_000_000u64.to_le_bytes()).unwrap();
    assert!(st::read_header(&mut File::open(&p).unwrap()).is_err());
}

fn setup() -> (tempfile::TempDir, std::path::PathBuf, std::path::PathBuf) {
    let d = tempfile::tempdir().unwrap();
    let root = d.path().to_path_buf();
    let dir = root.join("shards");
    fs::create_dir_all(&dir).unwrap();
    for n in ["a", "b"] {
        write_shard(&txn::final_path(&dir, n), &[0.0; 6], &[0; 4], 0);
    }
    fs::write(root.join(txn::MANIFEST), r#"{"format": 1, "step": 0}"#).unwrap();
    (d, root, dir)
}

fn step_of(root: &Path) -> u64 {
    let v: serde_json::Value = serde_json::from_slice(&fs::read(root.join(txn::MANIFEST)).unwrap()).unwrap();
    v["step"].as_u64().unwrap()
}

fn first_w(dir: &Path, n: &str) -> f32 {
    let mut f = File::open(txn::final_path(dir, n)).unwrap();
    let h = st::read_header(&mut f).unwrap();
    let mut b = [0u8; 4];
    f.read_exact_at_start(&h, &mut b);
    f32::from_le_bytes(b)
}

trait ReadFirst {
    fn read_exact_at_start(&mut self, h: &st::Header, out: &mut [u8]);
}
impl ReadFirst for File {
    fn read_exact_at_start(&mut self, h: &st::Header, out: &mut [u8]) {
        use std::io::{Read, Seek, SeekFrom};
        self.seek(SeekFrom::Start(h.data_start)).unwrap();
        self.read_exact(out).unwrap();
    }
}

#[test]
fn commit_makes_staged_shards_live() {
    let (_d, root, dir) = setup();
    for n in ["a", "b"] {
        write_shard(&txn::next_path(&dir, n), &[1.0; 6], &[0; 4], 0);
    }
    let names = vec!["a".to_string(), "b".to_string()];
    txn::commit(&root, &dir, &names, r#"{"format": 1, "step": 1}"#, true).unwrap();
    assert_eq!(step_of(&root), 1);
    assert_eq!(first_w(&dir, "a"), 1.0);
    assert_eq!(first_w(&dir, "b"), 1.0);
    assert!(!root.join(txn::JOURNAL).exists());
    assert!(!txn::next_path(&dir, "a").exists());
    assert_eq!(txn::recover(&root, &dir).unwrap(), "clean");
}

#[test]
fn crash_after_journal_rolls_forward() {
    let (_d, root, dir) = setup();
    for n in ["a", "b"] {
        write_shard(&txn::next_path(&dir, n), &[2.0; 6], &[0; 4], 0);
    }
    // the journal was written and one rename happened, then the power went out
    let j = serde_json::json!({"manifest": {"format": 1, "step": 7}, "names": ["a", "b"]});
    fs::write(root.join(txn::JOURNAL), j.to_string()).unwrap();
    fs::rename(txn::next_path(&dir, "a"), txn::final_path(&dir, "a")).unwrap();
    assert_eq!(txn::recover(&root, &dir).unwrap(), "rolled_forward");
    assert_eq!(step_of(&root), 7);
    assert_eq!((first_w(&dir, "a"), first_w(&dir, "b")), (2.0, 2.0));
    assert!(!root.join(txn::JOURNAL).exists());
}

#[test]
fn crash_before_journal_rolls_back() {
    let (_d, root, dir) = setup();
    write_shard(&txn::next_path(&dir, "a"), &[3.0; 6], &[0; 4], 0);
    fs::write(dir.join("b.tmp.safetensors"), b"half-written").unwrap();
    assert_eq!(txn::recover(&root, &dir).unwrap(), "rolled_back");
    assert_eq!(step_of(&root), 0);
    assert_eq!(first_w(&dir, "a"), 0.0, "the old version is untouched");
    assert!(!txn::next_path(&dir, "a").exists());
    assert!(!dir.join("b.tmp.safetensors").exists());
}

#[test]
fn rollback_discards_staged_versions() {
    let (_d, _root, dir) = setup();
    write_shard(&txn::next_path(&dir, "a"), &[4.0; 6], &[0; 4], 0);
    txn::rollback(&dir, &["a".into(), "zz-never-staged".into()]).unwrap();
    assert!(!txn::next_path(&dir, "a").exists());
    assert_eq!(first_w(&dir, "a"), 0.0);
}

#[test]
fn scan_counts_nan_and_inf() {
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("n.safetensors");
    // f32: one NaN, one -Inf; bf16: +Inf (0x7F80) and NaN (0x7FC1); 0xFF7F is finite
    write_shard(&p, &[1.0, f32::NAN, 2.0, f32::NEG_INFINITY, 0.0, 5.0], &[0x7F80, 0x3F80, 0x7FC1, 0xFF7F], 9);
    let (n, bad) = scan::nonfinite(&p).unwrap();
    assert_eq!(n, 4);
    assert_eq!(bad, vec![("w".to_string(), 2), ("h".to_string(), 2)]);
}
