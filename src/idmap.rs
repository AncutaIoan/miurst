use anyhow::Result;
use serde::{Serialize, Deserialize};
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::Path;

use crate::chunkstore::ChunkId;
use crate::metastore::MetaId;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MappingEntry {
    pub chunk_id: ChunkId,
    pub meta_id: MetaId,
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct IdMap {
    entries: Vec<Option<MappingEntry>>,
}

impl IdMap {
    pub fn new() -> Self {
        Self { entries: Vec::new() }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Set mapping for a given HNSW node id.
    pub fn set(&mut self, node_id: usize, chunk_id: ChunkId, meta_id: MetaId) {
        if node_id >= self.entries.len() {
            self.entries.resize(node_id + 1, None);
        }
        self.entries[node_id] = Some(MappingEntry { chunk_id, meta_id });
    }

    /// Get mapping for a node id.
    pub fn get(&self, node_id: usize) -> Option<&MappingEntry> {
        self.entries.get(node_id)?.as_ref()
    }

    /// Save mapping to disk as MessagePack.
    pub fn save<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        let bytes = rmp_serde::to_vec(self)?;
        let mut file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)?;
        file.write_all(&bytes)?;
        file.flush()?;
        Ok(())
    }

    /// Load mapping from disk.
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self> {
        let mut file = File::open(path)?;
        let mut buf = Vec::new();
        file.read_to_end(&mut buf)?;
        let map: IdMap = rmp_serde::from_slice(&buf)?;
        Ok(map)
    }
}
