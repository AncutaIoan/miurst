use anyhow::{Result, bail};
use crc32fast::Hasher as Crc32;
use serde::{Deserialize, Serialize};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// How much WAL data we buffer in memory before flushing to disk.
/// 512KB is a good balance for most machines (Windows/Linux/macOS).
const WAL_BUFFER_BYTES: usize = 512 * 1024;
#[derive(Debug, Clone, Copy)]
pub enum FsyncPolicy {
    /// Never call fsync/sync_data (fastest, unsafe).
    Never,
    /// Call sync_data() on every flush (safest, slowest).
    Always,
    /// Call sync_data() at most once per given interval.
    Interval(Duration),
}

/// A single WAL record.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalEntry {
    pub embedding: Vec<f32>,
    pub chunk_id: u64,
    pub meta_id: u64,
    /// Optional user-facing ID (UUID)
    pub external_id: String,
}

/// WAL writer + reader with buffered writes.
pub struct Wal {
    path: PathBuf,
    file: File,
    /// In-memory buffer of encoded records.
    buf: Vec<u8>,
    /// How often we fsync.
    fsync_policy: FsyncPolicy,
    /// Last time we did sync_data (for Interval policy).
    last_sync: Option<Instant>,
}

impl Wal {
    /// Open an existing WAL or create a new one.
    /// This matches your existing API and *does not* fsync on flush
    /// (good for benchmarks / maximum throughput).
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        Self::open_with_policy(path, FsyncPolicy::Never)
    }

    /// New flexible open with policy.
    pub fn open_with_policy<P: AsRef<Path>>(path: P, policy: FsyncPolicy) -> Result<Self> {
        let path_buf = path.as_ref().to_path_buf();

        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .read(true)
            .open(&path_buf)?;

        Ok(Self {
            path: path_buf,
            file,
            buf: Vec::with_capacity(WAL_BUFFER_BYTES),
            fsync_policy: policy,
            last_sync: None,
        })
    }

    /// Internal: flush the in-memory buffer to the file.
    #[inline]
    pub fn flush_buf(&mut self) -> Result<()> {
        if self.buf.is_empty() {
            return Ok(());
        }

        // Append everything at once (file is in append mode).
        self.file.write_all(&self.buf)?;
        self.file.flush()?; // push into OS page cache

        match self.fsync_policy {
            FsyncPolicy::Never => {
                // nothing
            }
            FsyncPolicy::Always => {
                self.file.sync_data()?; // fully durable
                self.last_sync = Some(Instant::now());
            }
            FsyncPolicy::Interval(interval) => {
                let now = Instant::now();
                let do_sync = match self.last_sync {
                    None => true,
                    Some(last) => now.duration_since(last) >= interval,
                };
                if do_sync {
                    self.file.sync_data()?;
                    self.last_sync = Some(now);
                }
            }
        }

        self.buf.clear();
        Ok(())
    }

    /// Encode a WalEntry into a binary payload.
    fn encode_entry_payload(entry: &WalEntry) -> Result<Vec<u8>> {
        let mut payload =
            Vec::with_capacity(8 + 8 + 4 + entry.external_id.len() + 4 + entry.embedding.len() * 4);

        // chunk_id
        payload.extend_from_slice(&entry.chunk_id.to_le_bytes());
        // meta_id
        payload.extend_from_slice(&entry.meta_id.to_le_bytes());

        // external_id
        let ext_bytes = entry.external_id.as_bytes();
        if ext_bytes.len() > u32::MAX as usize {
            bail!("external_id too long for WAL");
        }
        payload.extend_from_slice(&(ext_bytes.len() as u32).to_le_bytes());
        payload.extend_from_slice(ext_bytes);

        // embedding
        if entry.embedding.len() > u32::MAX as usize {
            bail!("embedding too long for WAL");
        }
        payload.extend_from_slice(&(entry.embedding.len() as u32).to_le_bytes());
        for &v in &entry.embedding {
            payload.extend_from_slice(&v.to_le_bytes());
        }

        Ok(payload)
    }

    /// Decode a WalEntry payload from bytes.
    fn decode_entry_payload(mut payload: &[u8]) -> Result<WalEntry> {
        use std::mem::size_of;

        let mut take_u64 = |buf: &mut &[u8]| -> Result<u64> {
            if buf.len() < size_of::<u64>() {
                bail!("WAL payload truncated (u64)");
            }
            let (head, tail) = buf.split_at(size_of::<u64>());
            *buf = tail;
            Ok(u64::from_le_bytes(head.try_into().unwrap()))
        };

        let mut take_u32 = |buf: &mut &[u8]| -> Result<u32> {
            if buf.len() < size_of::<u32>() {
                bail!("WAL payload truncated (u32)");
            }
            let (head, tail) = buf.split_at(size_of::<u32>());
            *buf = tail;
            Ok(u32::from_le_bytes(head.try_into().unwrap()))
        };

        // chunk_id
        let chunk_id = take_u64(&mut payload)?;
        // meta_id
        let meta_id = take_u64(&mut payload)?;

        // external_id
        let ext_len = take_u32(&mut payload)? as usize;
        if payload.len() < ext_len {
            bail!("WAL payload truncated (external_id)");
        }
        let (ext_bytes, rest) = payload.split_at(ext_len);
        payload = rest;
        let external_id = String::from_utf8(ext_bytes.to_vec())?;

        // embedding
        let emb_len = take_u32(&mut payload)? as usize;
        let needed = emb_len * size_of::<f32>();
        if payload.len() < needed {
            bail!("WAL payload truncated (embedding)");
        }

        let (emb_bytes, _rest) = payload.split_at(needed);
        let mut embedding = Vec::with_capacity(emb_len);

        for chunk in emb_bytes.chunks_exact(size_of::<f32>()) {
            let v = f32::from_le_bytes(chunk.try_into().unwrap());
            embedding.push(v);
        }

        Ok(WalEntry {
            embedding,
            chunk_id,
            meta_id,
            external_id,
        })
    }

    /// Append a WAL entry. We encode it and store it in our in-memory buffer.
    /// When the buffer gets large enough, we flush it to disk in one go.
    pub fn append(&mut self, entry: &WalEntry) -> Result<()> {
        // Encode entry to binary payload
        let payload = Self::encode_entry_payload(entry)?;
        let len = payload.len();
        if len > u32::MAX as usize {
            bail!("WAL entry too large");
        }

        // Compute CRC over payload
        let mut hasher = Crc32::new();
        hasher.update(&payload);
        let crc = hasher.finalize();

        let len_u32 = (len as u32).to_le_bytes();
        let crc_u32 = crc.to_le_bytes();

        // Record layout: [len][crc][payload]
        let needed = 4 + 4 + len;
        if self.buf.len() + needed > WAL_BUFFER_BYTES {
            self.flush_buf()?;
        }

        self.buf.extend_from_slice(&len_u32);
        self.buf.extend_from_slice(&crc_u32);
        self.buf.extend_from_slice(&payload);

        Ok(())
    }

    /// Iterate through WAL entries (for recovery).
    ///
    /// We flush the in-memory buffer so disk contents are complete,
    /// then read from the beginning of the file.
    ///
    /// Truncated or CRC-bad record at the end is treated as
    /// "ignore tail and stop replay" rather than fatal.
    pub fn replay(&mut self) -> Result<Vec<WalEntry>> {
        // ensure buffered bytes are persisted before reading
        self.flush_buf()?;

        let mut entries = Vec::new();

        // Rewind to start for replay
        self.file.seek(SeekFrom::Start(0))?;

        loop {
            let mut len_bytes = [0u8; 4];
            match self.file.read_exact(&mut len_bytes) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                    // Clean EOF: we're done.
                    break;
                }
                Err(e) => return Err(e.into()),
            }

            let len = u32::from_le_bytes(len_bytes) as usize;

            let mut crc_bytes = [0u8; 4];
            if let Err(e) = self.file.read_exact(&mut crc_bytes) {
                // Truncated header at tail → stop replay.
                if e.kind() == std::io::ErrorKind::UnexpectedEof {
                    break;
                } else {
                    return Err(e.into());
                }
            }
            let stored_crc = u32::from_le_bytes(crc_bytes);

            let mut payload = vec![0u8; len];
            if let Err(e) = self.file.read_exact(&mut payload) {
                // Truncated payload at tail → stop replay.
                if e.kind() == std::io::ErrorKind::UnexpectedEof {
                    break;
                } else {
                    return Err(e.into());
                }
            }

            // Compute CRC
            let mut hasher = Crc32::new();
            hasher.update(&payload);
            let computed_crc = hasher.finalize();

            if computed_crc != stored_crc {
                // We hit a torn write at the end; ignore tail and stop.
                break;
            }

            let entry = Self::decode_entry_payload(&payload)?;
            entries.push(entry);
        }

        Ok(entries)
    }

    /// Truncate the WAL (after snapshot).
    ///
    /// After a full snapshot, WAL contents are no longer needed:
    /// the snapshot already reflects all in-memory state.
    pub fn truncate(&mut self) -> Result<()> {
        // Discard buffered data
        self.buf.clear();

        // Simply re-open with truncate. This implicitly drops the old file handle.
        self.file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&self.path)?;

        // Reset file cursor (optional, but clean)
        self.file.seek(SeekFrom::Start(0))?;

        Ok(())
    }


}

impl Drop for Wal {
    fn drop(&mut self) {
        // Best-effort flush on drop; ignore errors.
        let _ = self.flush_buf();
    }
}
