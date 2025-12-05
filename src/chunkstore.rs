use anyhow::{Result, bail};
use std::fs::{OpenOptions, File};
use std::io::{Read, Write, Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub type ChunkId = u64;

pub struct ChunkStore {
    path: PathBuf,
    file: File,
    /// Offsets of each chunk record in the file (where the length prefix starts).
    offsets: Vec<u64>,
}

impl ChunkStore {
    /// Open a chunk store. If the file doesn't exist, it's created empty.
    /// If it exists, the offsets index is rebuilt by scanning the file once.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path_buf = path.as_ref().to_path_buf();
        let file_exists = path_buf.exists();

        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .open(&path_buf)?;

        let offsets = if file_exists {
            Self::rebuild_index(&mut file)?
        } else {
            Vec::new()
        };

        Ok(Self { path: path_buf, file, offsets })
    }

    /// Total number of chunks.
    pub fn len(&self) -> usize {
        self.offsets.len()
    }

    pub fn is_empty(&self) -> bool {
        self.offsets.is_empty()
    }

    /// Append a new text chunk. Returns its ChunkId.
    pub fn insert(&mut self, text: &str) -> Result<ChunkId> {
        let bytes = text.as_bytes();
        let len = bytes.len();
        if len > u32::MAX as usize {
            bail!("chunk too large (> u32::MAX)");
        }
        let len_u32 = len as u32;

        // Seek to end
        let end = self.file.seek(SeekFrom::End(0))?;
        let id = self.offsets.len() as ChunkId;

        // Write length prefix
        let len_bytes = len_u32.to_le_bytes();
        self.file.write_all(&len_bytes)?;
        self.file.write_all(bytes)?;
        self.file.flush()?;

        self.offsets.push(end);
        Ok(id)
    }

    /// Get a chunk by id as UTF-8 String.
    pub fn get(&mut self, id: ChunkId) -> Result<String> {
        let idx = id as usize;
        if idx >= self.offsets.len() {
            bail!("chunk id {} out of range", id);
        }

        let offset = self.offsets[idx];
        self.file.seek(SeekFrom::Start(offset))?;

        let mut len_bytes = [0u8; 4];
        self.file.read_exact(&mut len_bytes)?;
        let len = u32::from_le_bytes(len_bytes) as usize;

        let mut buf = vec![0u8; len];
        self.file.read_exact(&mut buf)?;

        let s = String::from_utf8(buf)
            .map_err(|e| anyhow::anyhow!("invalid UTF-8 chunk: {}", e))?;
        Ok(s)
    }

    /// Rebuild offsets index by scanning the file once.
    fn rebuild_index(file: &mut File) -> Result<Vec<u64>> {
        let mut offsets = Vec::new();
        file.seek(SeekFrom::Start(0))?;

        loop {
            let pos = file.stream_position()?;
            let mut len_bytes = [0u8; 4];

            match file.read_exact(&mut len_bytes) {
                Ok(()) => {
                    let len = u32::from_le_bytes(len_bytes) as u64;
                    offsets.push(pos);
                    // Skip over chunk body
                    file.seek(SeekFrom::Current(len as i64))?;
                }
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                    // Reached clean end
                    break;
                }
                Err(e) => return Err(e.into()),
            }
        }

        Ok(offsets)
    }
}
