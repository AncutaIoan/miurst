use anyhow::{Result, bail};
use crc32fast::Hasher as Crc32;
use serde::{Serialize, Deserialize};
use std::fs::{OpenOptions, File};
use std::io::{Read, Write, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// How much WAL data we buffer in memory before flushing to disk.
/// 512KB is a good balance for most machines (Windows/Linux/macOS).
const WAL_BUFFER_BYTES: usize = 512 * 1024;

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
    /// We batch these and write them in big chunks.
    buf: Vec<u8>,
}

impl Wal {
    /// Open an existing WAL or create a new one.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path_buf = path.as_ref().to_path_buf();

        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(&path_buf)?;

        Ok(Self {
            path: path_buf,
            file,
            buf: Vec::with_capacity(WAL_BUFFER_BYTES),
        })
    }

    /// Internal: flush the in-memory buffer to the end of the file.
    #[inline]
    fn flush_buf(&mut self) -> Result<()> {
        if self.buf.is_empty() {
            return Ok(());
        }

        // Seek to end once, append all buffered bytes, flush OS buffers.
        self.file.seek(SeekFrom::End(0))?;
        self.file.write_all(&self.buf)?;
        self.file.flush()?; // cross-platform; does *not* fsync, but ensures OS sees it

        self.buf.clear();
        Ok(())
    }

    /// Append a WAL entry. We encode it and store it in our in-memory buffer.
    /// When the buffer gets large enough, we flush it to disk in one go.
    pub fn append(&mut self, entry: &WalEntry) -> Result<()> {
        // Serialize entry to MessagePack
        let payload = rmp_serde::to_vec(entry)?;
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

        // If this record doesn't fit in the remaining buffer, flush first.
        let needed = 4 + len + 4;
        if self.buf.len() + needed > WAL_BUFFER_BYTES {
            self.flush_buf()?;
        }

        // Append [len][payload][crc] to the in-memory buffer.
        self.buf.extend_from_slice(&len_u32);
        self.buf.extend_from_slice(&payload);
        self.buf.extend_from_slice(&crc_u32);

        Ok(())
    }

    /// Iterate through WAL entries (for recovery).
    ///
    /// We first flush the in-memory buffer so disk contents are complete,
    /// then read from the beginning of the file.
    pub fn replay(&mut self) -> Result<Vec<WalEntry>> {
        // ensure buffered bytes are persisted before reading
        self.flush_buf()?;

        let mut entries = Vec::new();

        self.file.seek(SeekFrom::Start(0))?;

        loop {
            let pos = self.file.stream_position()?;

            // Try to read entry length
            let mut len_bytes = [0u8; 4];
            match self.file.read_exact(&mut len_bytes) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(e.into()),
            }

            let len = u32::from_le_bytes(len_bytes) as usize;

            // Read payload
            let mut payload = vec![0u8; len];
            self.file.read_exact(&mut payload)?;

            // Read CRC
            let mut crc_bytes = [0u8; 4];
            self.file.read_exact(&mut crc_bytes)?;
            let stored_crc = u32::from_le_bytes(crc_bytes);

            // Compute CRC
            let mut hasher = Crc32::new();
            hasher.update(&payload);
            let computed_crc = hasher.finalize();

            if computed_crc != stored_crc {
                bail!(
                    "WAL corruption at offset {}: stored_crc={}, computed_crc={}",
                    pos,
                    stored_crc,
                    computed_crc
                );
            }

            // Decode entry
            let entry: WalEntry = rmp_serde::from_slice(&payload)?;
            entries.push(entry);
        }

        Ok(entries)
    }

    /// Truncate the WAL (after snapshot).
    ///
    /// After a full snapshot, WAL contents are no longer needed:
    /// the snapshot already reflects all in-memory state.
    pub fn truncate(&mut self) -> Result<()> {
        // Discard anything pending in RAM
        self.buf.clear();

        // Clear the file itself
        self.file.set_len(0)?;
        self.file.flush()?; // OS-level flush, portable

        Ok(())
    }
}

/// Best-effort flush of the buffer when the WAL is dropped.
/// This covers normal process shutdown on Windows/Linux/macOS.
impl Drop for Wal {
    fn drop(&mut self) {
        // Ignore errors on drop; nothing we can sensibly do here.
        let _ = self.flush_buf();
    }
}
