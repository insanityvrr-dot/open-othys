//! Crash-safe transactions over a directory of shards.
//!
//! Updated shards are staged as `<name>.next.safetensors`. `commit` writes a
//! journal (the new manifest plus the staged names), renames every staged
//! shard into place, writes the manifest, then removes the journal. After a
//! crash, `recover` finishes a journalled commit (roll forward) or deletes
//! staged files that were never journalled (roll back).

use serde_json::Value;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

pub const MANIFEST: &str = "sundance.json";
pub const JOURNAL: &str = "COMMIT.json";

pub fn final_path(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{name}.safetensors"))
}

pub fn next_path(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{name}.next.safetensors"))
}

/// Make a directory's entries (renames, creations) durable.
pub fn sync_dir(dir: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        File::open(dir)?.sync_all()?;
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
    }
    Ok(())
}

/// Write `data` to `path` atomically: temp file, fsync, rename.
pub fn atomic_write(path: &Path, data: &[u8], sync_parent: bool) -> io::Result<()> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    {
        let mut f = File::create(&tmp)?;
        f.write_all(data)?;
        f.sync_all()?;
    }
    fs::rename(&tmp, path)?;
    if sync_parent {
        if let Some(p) = path.parent() {
            sync_dir(p)?;
        }
    }
    Ok(())
}

pub fn commit(root: &Path, dir: &Path, names: &[String], manifest_json: &str, durable: bool) -> io::Result<()> {
    let manifest: Value = serde_json::from_str(manifest_json)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, format!("manifest is not JSON: {e}")))?;
    let journal = root.join(JOURNAL);
    if !names.is_empty() {
        let j = serde_json::json!({ "manifest": manifest, "names": names });
        atomic_write(&journal, serde_json::to_string_pretty(&j).unwrap().as_bytes(), durable)?;
        for n in names {
            fs::rename(next_path(dir, n), final_path(dir, n))?;
        }
        if durable {
            sync_dir(dir)?;
        }
    }
    atomic_write(&root.join(MANIFEST), manifest_json.as_bytes(), durable)?;
    if !names.is_empty() {
        fs::remove_file(&journal)?;
        if durable {
            sync_dir(root)?;
        }
    }
    Ok(())
}

pub fn rollback(dir: &Path, names: &[String]) -> io::Result<()> {
    for n in names {
        match fs::remove_file(next_path(dir, n)) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
            _ => {}
        }
    }
    Ok(())
}

fn is_stale(name: &str) -> bool {
    name.ends_with(".next.safetensors") || name.ends_with(".tmp.safetensors")
}

/// Bring `root` to a consistent state. Returns "clean", "rolled_forward" or
/// "rolled_back".
pub fn recover(root: &Path, dir: &Path) -> io::Result<&'static str> {
    let journal = root.join(JOURNAL);
    let mut action = "clean";
    if journal.exists() {
        let j: Value = serde_json::from_slice(&fs::read(&journal)?)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("corrupt journal: {e}")))?;
        let names = j["names"].as_array().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "journal has no names"))?;
        for n in names {
            let n = n.as_str().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "bad name in journal"))?;
            let nxt = next_path(dir, n);
            if nxt.exists() {
                fs::rename(&nxt, final_path(dir, n))?;
            }
        }
        sync_dir(dir)?;
        let manifest = serde_json::to_string_pretty(&j["manifest"]).unwrap();
        atomic_write(&root.join(MANIFEST), manifest.as_bytes(), true)?;
        fs::remove_file(&journal)?;
        sync_dir(root)?;
        action = "rolled_forward";
    }
    if dir.is_dir() {
        for e in fs::read_dir(dir)? {
            let e = e?;
            if is_stale(&e.file_name().to_string_lossy()) {
                fs::remove_file(e.path())?;
                if action == "clean" {
                    action = "rolled_back";
                }
            }
        }
    }
    Ok(action)
}
