use anyhow::Result;
use serde_json::Value;
use std::sync::Arc;
use tokio::sync::RwLock;
use uuid::Uuid;

use crate::chunkstore::ChunkStore;
use crate::hnsw::{l2, Graph};
use crate::idmap::{IdMap, MappingEntry};
use crate::metastore::{MetaRecord, MetaStore};

#[derive(Debug, Clone)]
pub struct QueryHit {
    pub external_id: String,
    pub score: f32,
    pub chunk: String,
    pub metadata: Value,
}

pub struct EmbeddedDB {
    /// HNSW vector index (in-memory)
    pub index: Arc<RwLock<Graph>>,

    /// Persistent stores
    pub chunks: Arc<RwLock<ChunkStore>>,
    pub meta: Arc<RwLock<MetaStore>>,
    pub idmap: Arc<RwLock<IdMap>>,
}

impl EmbeddedDB {
    pub fn new(m: usize, ef: usize, chunk_path: &str, meta_path: &str) -> Result<Self> {
        Ok(Self {
            index: Arc::new(RwLock::new(Graph::new(m, ef, l2))),
            chunks: Arc::new(RwLock::new(ChunkStore::open(chunk_path)?)),
            meta: Arc::new(RwLock::new(MetaStore::open(meta_path)?)),
            idmap: Arc::new(RwLock::new(IdMap::new())),
        })
    }

    /// Insert a new text chunk + embedding + metadata.
    pub async fn insert(
        &self,
        embedding: Vec<f32>,
        text_chunk: String,
        metadata: Value,
    ) -> Result<String> {
        let external_id = Uuid::new_v4().to_string();

        // 1) Store chunk
        let chunk_id = {
            let mut cs = self.chunks.write().await;
            cs.insert(&text_chunk)?
        };

        // 2) Store metadata (MessagePack)
        let meta_record = MetaRecord { data: metadata };
        let meta_id = {
            let mut ms = self.meta.write().await;
            ms.insert(meta_record)?
        };

        // 3) Insert vector in HNSW
        let mut index = self.index.write().await;
        let internal_id = index.insert(embedding);

        // 4) Map internal → chunk_id + meta_id
        {
            let mut idmap = self.idmap.write().await;
            idmap.set(internal_id, chunk_id, meta_id);
        }

        Ok(external_id)
    }

    /// Query nearest neighbors.
    pub async fn query(
        &self,
        vector: Vec<f32>,
        top_k: usize,
        ef: usize,
    ) -> Result<Vec<QueryHit>> {
        let index = self.index.read().await;

        if index.enter_point.is_none() {
            return Ok(vec![]);
        }

        let internal_ids = index.search(&vector, top_k, ef);
        let mut results = vec![];

        for node_id in internal_ids {
            // -------- FIXED: Clone the mapping entry before dropping lock --------
            let entry = {
                let idmap = self.idmap.read().await;
                idmap.get(node_id as usize).cloned()
            };

            let Some(MappingEntry { chunk_id, meta_id }) = entry else {
                continue;
            };

            let chunk_text = {
                let mut cs = self.chunks.write().await;
                cs.get(chunk_id)?
            };

            let metadata = {
                let mut ms = self.meta.write().await;
                ms.get(meta_id)?.data
            };

            let stored_vec = &index.nodes[node_id as usize].embedding;
            let score = cosine_similarity(&vector, stored_vec);

            results.push(QueryHit {
                external_id: format!("{}", chunk_id),
                score,
                chunk: chunk_text,
                metadata,
            });
        }

        // Sort by descending score
        results.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        results.truncate(top_k);

        Ok(results)
    }

    /// Save persistent parts (index + idmap).
    pub async fn save_all(&self, dir: &str) -> Result<()> {
        tokio::fs::create_dir_all(dir).await.ok();

        let index_path = format!("{}/index.bin", dir);
        let idmap_path = format!("{}/idmap.msgpack", dir);

        self.index.read().await.save(&index_path).await?;
        self.idmap.read().await.save(&idmap_path)?;

        Ok(())
    }

    pub async fn load_all(&self, dir: &str) -> Result<()> {
        let index_path = format!("{}/index.bin", dir);
        let idmap_path = format!("{}/idmap.msgpack", dir);

        let loaded = Graph::load(&index_path, l2).await?;
        *self.index.write().await = loaded;

        let map = IdMap::load(&idmap_path)?;
        *self.idmap.write().await = map;

        Ok(())
    }
}

/// Cosine similarity util
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na == 0.0 || nb == 0.0 { 0.0 } else { dot / (na * nb) }
}
