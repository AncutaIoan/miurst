// src/metastore.rs
//
// Append-only metadata store using MessagePack encoding.
//
// Format: [u32 length][length bytes of MsgPack] repeated.
//

use anyhow::{Result, bail};
use serde::{Serialize, Deserialize};
use serde_json::Value as JsonValue;
use std::fs::{OpenOptions, File};
use std::io::{Read, Write, Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub type MetaId = u64;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetaRecord {
    //TODO THINKING OF getting rid of this for the time being and going full encrypted binary (not sure if it should be done at "db" or end user lvl
    /// Arbitrary JSON-like metadata (can be nested).
    pub data: JsonValue,
}

pub struct MetaStore {
    #[allow(dead_code)]
    path: PathBuf,
    file: File,
    offsets: Vec<u64>,
}

impl MetaStore {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path_buf = path.as_ref().to_path_buf();
        let file_exists = path_buf.exists();

        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path_buf)?;

        let offsets = if file_exists {
            Self::rebuild_index(&mut file)?
        } else {
            Vec::new()
        };

        Ok(Self { path: path_buf, file, offsets })
    }

    pub fn len(&self) -> usize {
        self.offsets.len()
    }

    pub fn is_empty(&self) -> bool {
        self.offsets.is_empty()
    }

    /// Append a new metadata record. Returns its MetaId.
    pub fn insert(&mut self, meta: MetaRecord) -> Result<MetaId> {
        let bytes = rmp_serde::to_vec(&meta)?;
        let len = bytes.len();
        if len > u32::MAX as usize {
            bail!("metadata record too large (> u32::MAX)");
        }
        let len_u32 = len as u32;

        let end = self.file.seek(SeekFrom::End(0))?;
        let id = self.offsets.len() as MetaId;

        let len_bytes = len_u32.to_le_bytes();
        self.file.write_all(&len_bytes)?;
        self.file.write_all(&bytes)?;
        self.file.flush()?;

        self.offsets.push(end);
        Ok(id)
    }

    /// Read a metadata record by id.
    pub fn get(&mut self, id: MetaId) -> Result<MetaRecord> {
        let idx = id as usize;
        if idx >= self.offsets.len() {
            bail!("metadata id {} out of range", id);
        }

        let offset = self.offsets[idx];
        self.file.seek(SeekFrom::Start(offset))?;

        let mut len_bytes = [0u8; 4];
        self.file.read_exact(&mut len_bytes)?;
        let len = u32::from_le_bytes(len_bytes) as usize;

        let mut buf = vec![0u8; len];
        self.file.read_exact(&mut buf)?;

        let rec: MetaRecord = rmp_serde::from_slice(&buf)?;
        Ok(rec)
    }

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
                    file.seek(SeekFrom::Current(len as i64))?;
                }
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                    break;
                }
                Err(e) => return Err(e.into()),
            }
        }

        Ok(offsets)
    }
}
