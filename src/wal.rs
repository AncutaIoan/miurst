use anyhow::{Result, bail};
use crc32fast::Hasher as Crc32;
use serde::{Serialize, Deserialize};
use std::fs::{OpenOptions, File};
use std::io::{Read, Write, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// A single WAL record.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalEntry {
    pub embedding: Vec<f32>,
    pub chunk_id: u64,
    pub meta_id: u64,
    /// Optional user-facing ID (UUID)
    pub external_id: String,
}

/// WAL writer + reader.
pub struct Wal {
    path: PathBuf,
    file: File,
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

        Ok(Self { path: path_buf, file })
    }

    /// Append a WAL entry and flush it to disk.
    pub fn append(&mut self, entry: &WalEntry) -> Result<()> {
        let payload = rmp_serde::to_vec(entry)?;
        let len = payload.len();
        if len > u32::MAX as usize {
            bail!("WAL entry too large");
        }

        let mut hasher = Crc32::new();
        hasher.update(&payload);
        let crc = hasher.finalize();

        // Format: [len][payload][crc]
        let len_u32 = (len as u32).to_le_bytes();
        let crc_u32 = crc.to_le_bytes();

        self.file.seek(SeekFrom::End(0))?;
        self.file.write_all(&len_u32)?;
        self.file.write_all(&payload)?;
        self.file.write_all(&crc_u32)?;

        self.file.flush()?; // ensures WAL is durable

        Ok(())
    }

    /// Iterate through WAL entries (for recovery).
    pub fn replay(&mut self) -> Result<Vec<WalEntry>> {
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
    pub fn truncate(&mut self) -> Result<()> {
        self.file.set_len(0)?;
        self.file.flush()?;
        Ok(())
    }
}
