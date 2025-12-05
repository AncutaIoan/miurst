use anyhow::Result;
use serde_json::Value;
use std::sync::Arc;
use tokio::sync::RwLock;
use uuid::Uuid;

use crate::hnsw::{Graph, l2};
use crate::chunkstore::ChunkStore;
use crate::metastore::{MetaStore, MetaRecord};
use crate::idmap::{IdMap, MappingEntry};

// NEW: paged index save/load
use crate::index_builder::save_graph_paged;
use crate::index_loader::load_graph_paged;

/// One query result row.
#[derive(Debug, Clone)]
pub struct QueryHit {
    /// External ID you expose (right now we use chunk_id as string).
    pub external_id: String,
    /// Cosine similarity between query embedding and stored vector.
    pub score: f32,
    /// Original text chunk.
    pub chunk: String,
    /// Arbitrary JSON-like metadata.
    pub metadata: Value,
}

/// High-level embedded DB: HNSW + chunk store + metadata + id mapping.
///
/// Persistence model:
/// - ChunkStore & MetaStore are append-only and flushed on each insert.
/// - HNSW graph is periodically snapshotted using a paged index file (index.db)
///   via save_graph_paged (atomic tmp -> rename).
/// - IdMap is stored as MessagePack (idmap.msgpack).
pub struct EmbeddedDB {
    /// HNSW vector index (in-memory)
    pub index: Arc<RwLock<Graph>>,

    /// Persistent stores
    pub chunks: Arc<RwLock<ChunkStore>>,
    pub meta: Arc<RwLock<MetaStore>>,
    pub idmap: Arc<RwLock<IdMap>>,
}

impl EmbeddedDB {
    /// Create a new DB instance.
    ///
    /// `chunk_path` and `meta_path` are the on-disk files for text chunks
    /// and metadata respectively. The HNSW index and IdMap will be persisted
    /// via `save_all(dir)` / `load_all(dir)` into:
    ///
    /// - `<dir>/index.db`      (paged HNSW snapshot)
    /// - `<dir>/idmap.msgpack` (MessagePack mapping)
    pub fn new(m: usize, ef: usize, chunk_path: &str, meta_path: &str) -> Result<Self> {
        Ok(Self {
            index: Arc::new(RwLock::new(Graph::new(m, ef, l2))),
            chunks: Arc::new(RwLock::new(ChunkStore::open(chunk_path)?)),
            meta: Arc::new(RwLock::new(MetaStore::open(meta_path)?)),
            idmap: Arc::new(RwLock::new(IdMap::new())),
        })
    }

    /// Insert a new text chunk + embedding + metadata.
    ///
    /// Embedding is done at service level (RAG layer) and passed in here.
    /// Returns an external UUID that you *could* expose to the caller.
    pub async fn insert(
        &self,
        embedding: Vec<f32>,
        text_chunk: String,
        metadata: Value,
    ) -> Result<String> {
        let external_id = Uuid::new_v4().to_string();

        // 1) Store chunk text
        let chunk_id = {
            let mut cs = self.chunks.write().await;
            cs.insert(&text_chunk)?
        };

        // 2) Store metadata as MetaRecord via MessagePack
        let meta_record = MetaRecord { data: metadata };
        let meta_id = {
            let mut ms = self.meta.write().await;
            ms.insert(meta_record)?
        };

        // 3) Insert vector into HNSW (in-memory)
        let mut index = self.index.write().await;
        let internal_id = index.insert(embedding);

        // 4) Map internal node id → {chunk_id, meta_id}
        {
            let mut idmap = self.idmap.write().await;
            idmap.set(internal_id, chunk_id, meta_id);
        }

        Ok(external_id)
    }

    /// Query nearest chunks by embedding.
    ///
    /// Returns top_k hits sorted by cosine similarity (best first).
    pub async fn query(
        &self,
        vector: Vec<f32>,
        top_k: usize,
        ef: usize,
    ) -> Result<Vec<QueryHit>> {
        let index_guard = self.index.read().await;

        if index_guard.enter_point.is_none() {
            return Ok(vec![]);
        }

        // HNSW search returns internal node IDs (u32 or usize depending on your Graph)
        let internal_ids = index_guard.search(&vector, top_k, ef);

        let mut results = Vec::with_capacity(internal_ids.len());

        for node_id in internal_ids {
            // Take a snapshot of the mapping entry so we don't hold the lock across I/O.
            let entry_opt = {
                let idmap = self.idmap.read().await;
                idmap.get(node_id as usize).cloned()
            };

            let Some(MappingEntry { chunk_id, meta_id }) = entry_opt else {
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

            // Compute cosine similarity against stored embedding
            let stored_vec = &index_guard.nodes[node_id as usize].embedding;
            let score = cosine_similarity(&vector, stored_vec);

            results.push(QueryHit {
                external_id: chunk_id.to_string(),
                score,
                chunk: chunk_text,
                metadata,
            });
        }

        // Sort best → worst
        results.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        results.truncate(top_k);

        Ok(results)
    }

    /// Snapshot current index + idmap using the **paged** writer.
    ///
    /// Writes:
    /// - `<dir>/index.db`      via `save_graph_paged` (tmp + rename, CRC, paged layout)
    /// - `<dir>/idmap.msgpack` via MessagePack
    ///
    /// ChunkStore and MetaStore are already persisted incrementally on insert.
    pub async fn save_all(&self, dir: &str) -> Result<()> {
        tokio::fs::create_dir_all(dir).await.ok();

        let index_path = format!("{}/index.db", dir);
        let idmap_path = format!("{}/idmap.msgpack", dir);

        // HNSW: paged, crash-safe snapshot
        {
            let index = self.index.read().await;
            // sync function, but fine in a small CLI/service; you can
            // swap to spawn_blocking later if needed.
            save_graph_paged(&index, &index_path)?;
        }

        // IdMap: MessagePack
        {
            let idmap = self.idmap.read().await;
            idmap.save(&idmap_path)?;
        }

        Ok(())
    }

    /// Load index + idmap snapshot from `<dir>`.
    ///
    /// Uses `load_graph_paged` to rebuild the in-memory Graph from the paged file.
    /// Assumes ChunkStore and MetaStore were already opened pointing to the
    /// correct files (you pass them to `new()`).
    pub async fn load_all(&self, dir: &str) -> Result<()> {
        let index_path = format!("{}/index.db", dir);
        let idmap_path = format!("{}/idmap.msgpack", dir);

        // Load paged index into an in-memory Graph
        let loaded_graph = load_graph_paged(&index_path)?;
        {
            let mut index = self.index.write().await;
            *index = loaded_graph;
        }

        // Load IdMap
        let loaded_map = IdMap::load(&idmap_path)?;
        {
            let mut idmap = self.idmap.write().await;
            *idmap = loaded_map;
        }

        Ok(())
    }
}

/// Cosine similarity util (you can move this to a shared module if you want).
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();

    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na * nb)
    }
}
