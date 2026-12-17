//! Read-ahead: warm the operating system's page cache for shards that will be
//! needed next, on a background thread, so the training thread finds them in
//! memory instead of waiting on the SSD.

use std::fs::File;
use std::io::Read;
use std::sync::mpsc::{sync_channel, SyncSender, TrySendError};
use std::thread;

pub struct Prefetcher {
    tx: SyncSender<String>,
}

fn warm(path: &str) {
    let Ok(mut f) = File::open(path) else { return };
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        // SAFETY: plain syscall on a valid descriptor.
        let rc = unsafe { libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_WILLNEED) };
        if rc == 0 {
            return;
        }
    }
    let mut buf = vec![0u8; 8 << 20];
    while let Ok(n) = f.read(&mut buf) {
        if n == 0 {
            break;
        }
    }
}

impl Prefetcher {
    pub fn new(depth: usize) -> Self {
        let (tx, rx) = sync_channel::<String>(depth.max(1));
        thread::Builder::new()
            .name("sundance-prefetch".into())
            .spawn(move || {
                for path in rx {
                    warm(&path);
                }
            })
            .expect("could not start the prefetch thread");
        Prefetcher { tx }
    }

    /// Queue a file; returns false (and drops the request) if the queue is full.
    pub fn submit(&self, path: String) -> bool {
        match self.tx.try_send(path) {
            Ok(()) => true,
            Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => false,
        }
    }
}
