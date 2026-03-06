use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use tokio::sync::RwLock;
use uuid::Uuid;
use tracing::{info, trace};

use crate::errors::Result;
use crate::chunkstore::ChunkStore;
use crate::hnsw::{l2, Graph, Inserter, SearchScratch};
use crate::idmap::{IdMap, MappingEntry};
use crate::index_builder::save_graph_paged;
use crate::index_loader::load_graph_paged;
use crate::metastore::{MetaRecord, MetaStore};
use crate::wal::{FsyncPolicy, Wal, WalEntry};
/// Configuration for EmbeddedDB.
#[derive(Debug, Clone)]
pub struct Config {
    pub m: usize,          // HNSW parameter
    pub ef_construction: usize, // HNSW parameter
    pub chunk_path: String,
    pub meta_path: String,
    pub wal_path: String,
    pub fsync_policy: FsyncPolicy,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            m: 16,
            ef_construction: 64,
            chunk_path: "chunks.db".to_string(),
            meta_path: "meta.db".to_string(),
            wal_path: "wal.log".to_string(),
            fsync_policy: FsyncPolicy::Never,
        }
    }
}
/// One query result row.
#[derive(Debug, Clone)]
pub struct QueryHit {
    pub external_id: String,
    pub score: f32,
    pub chunk: String,
    pub metadata: Value,
}

/// Batch insert item.
#[derive(Debug, Clone)]
pub struct BatchItem {
    pub embedding: Vec<f32>,
    pub text_chunk: String,
    pub metadata: Value,
}

/// High-level embedded DB: HNSW + chunk store + metadata + id mapping + WAL.
pub struct EmbeddedDB {
    pub index: Arc<RwLock<Graph>>,
    pub inserter: tokio::sync::Mutex<Inserter>,

    pub chunks: Arc<RwLock<ChunkStore>>,
    pub meta: Arc<RwLock<MetaStore>>,
    pub idmap: Arc<RwLock<IdMap>>,

    /// Write-ahead log for crash recovery
    pub wal: Arc<RwLock<Wal>>,
}

/// Normalize a vector in-place to unit L2 norm.
/// This makes L2 distance on these vectors equivalent to cosine distance.
fn normalize_in_place(v: &mut [f32]) {
    let norm_sq: f32 = v.iter().map(|x| x * x).sum();
    if norm_sq == 0.0 {
        return;
    }
    let norm = norm_sq.sqrt();
    for x in v.iter_mut() {
        *x /= norm;
    }
}

impl EmbeddedDB {
    pub fn new(
        m: usize,
        ef: usize,
        chunk_path: &str,
        meta_path: &str,
        wal_path: &str,
    ) -> Result<Self> {
        // Default: no fsync (good for benchmarks)
        Self::new_with_fsync_policy(
            m,
            ef,
            chunk_path,
            meta_path,
            wal_path,
            FsyncPolicy::Never,
        )
    }

    pub fn new_balanced(
        m: usize,
        ef: usize,
        chunk_path: &str,
        meta_path: &str,
        wal_path: &str,
    ) -> Result<Self> {
        Self::new_with_fsync_policy(
            m,
            ef,
            chunk_path,
            meta_path,
            wal_path,
            FsyncPolicy::Interval(std::time::Duration::from_millis(50)),
        )
    }

    pub fn new_with_fsync_policy(
        m: usize,
        ef: usize,
        chunk_path: &str,
        meta_path: &str,
        wal_path: &str,
        fsync_policy: FsyncPolicy,
    ) -> Result<Self> {
        Ok(Self {
            index: Arc::new(RwLock::new(Graph::new(m, ef, l2))),
            inserter: tokio::sync::Mutex::new(Inserter::new(1024)),
            chunks: Arc::new(RwLock::new(ChunkStore::open(chunk_path)?)),
            meta: Arc::new(RwLock::new(MetaStore::open(meta_path)?)),
            idmap: Arc::new(RwLock::new(IdMap::new())),
            wal: Arc::new(RwLock::new(Wal::open_with_policy(wal_path, fsync_policy)?)),
        })
    }

    /// Create a new EmbeddedDB with configuration.
    pub fn with_config(config: Config) -> Result<Self> {
        Self::new_with_fsync_policy(
            config.m,
            config.ef_construction,
            &config.chunk_path,
            &config.meta_path,
            &config.wal_path,
            config.fsync_policy,
        )
    }

    /// Insert a new item (embedding + text + metadata).
    /// WAL-first ensures crash safety.
    pub async fn insert(
        &self,
        mut embedding: Vec<f32>,
        text_chunk: String,
        metadata: Value,
    ) -> Result<String> {
        // Normalize embedding once. From this point on, everything (WAL + HNSW)
        // operates on unit vectors. L2 distance <-> cosine similarity.
        normalize_in_place(&mut embedding);

        let external_id = Uuid::new_v4().to_string();
        trace!("Inserting item with external_id: {}", external_id);

        // 1) Persist chunk
        let chunk_id = {
            let mut cs = self.chunks.write().await;
            cs.insert(&text_chunk)?
        };

        // 2) Persist metadata
        let meta_id = {
            let mut ms = self.meta.write().await;
            ms.insert(MetaRecord { data: metadata.clone() })?
        };

        // 3) WAL BEFORE touching HNSW (store normalized embedding)
        {
            let mut wal = self.wal.write().await;
            wal.append(&WalEntry {
                embedding: embedding.clone(),
                chunk_id,
                meta_id,
                external_id: external_id.clone(),
            })?;
        }

        // 4) Apply to in-memory HNSW (normalized embedding)
        let internal_id = {
            let mut idx = self.index.write().await;
            let mut ins = self.inserter.lock().await;
            ins.insert(&mut idx, embedding)
        };

        // 5) Update IdMap
        {
            let mut idmap = self.idmap.write().await;
            idmap.set(internal_id, chunk_id, meta_id);
        }

        info!("Inserted item {}", external_id);
        Ok(external_id)
    }

    /// Batch insert multiple items efficiently.
    /// Returns a vector of external IDs in the same order as input.
    pub async fn batch_insert(&self, items: Vec<BatchItem>) -> Result<Vec<String>> {
        if items.is_empty() {
            return Ok(vec![]);
        }

        info!("Batch inserting {} items", items.len());

        let mut external_ids = Vec::with_capacity(items.len());
        let mut normalized_embeddings = Vec::with_capacity(items.len());
        let mut text_chunks = Vec::with_capacity(items.len());
        let mut metadatas = Vec::with_capacity(items.len());

        // Prepare data
        for item in items {
            let mut embedding = item.embedding;
            normalize_in_place(&mut embedding);
            let external_id = Uuid::new_v4().to_string();
            external_ids.push(external_id);
            normalized_embeddings.push(embedding);
            text_chunks.push(item.text_chunk);
            metadatas.push(item.metadata);
        }

        // Batch persist chunks
        let chunk_ids = {
            let mut cs = self.chunks.write().await;
            let mut ids = Vec::with_capacity(text_chunks.len());
            for chunk in &text_chunks {
                ids.push(cs.insert(chunk)?);
            }
            ids
        };

        // Batch persist metadata
        let meta_ids = {
            let mut ms = self.meta.write().await;
            let mut ids = Vec::with_capacity(metadatas.len());
            for meta in &metadatas {
                ids.push(ms.insert(MetaRecord { data: meta.clone() })?);
            }
            ids
        };

        // Batch WAL
        {
            let mut wal = self.wal.write().await;
            for i in 0..external_ids.len() {
                wal.append(&WalEntry {
                    embedding: normalized_embeddings[i].clone(),
                    chunk_id: chunk_ids[i],
                    meta_id: meta_ids[i],
                    external_id: external_ids[i].clone(),
                })?;
            }
        }

        // Batch HNSW insert
        let internal_ids = {
            let mut idx = self.index.write().await;
            let mut ins = self.inserter.lock().await;
            let mut ids = Vec::with_capacity(normalized_embeddings.len());
            for emb in normalized_embeddings {
                ids.push(ins.insert(&mut idx, emb));
            }
            ids
        };

        // Batch IdMap update
        {
            let mut idmap = self.idmap.write().await;
            for i in 0..internal_ids.len() {
                idmap.set(internal_ids[i], chunk_ids[i], meta_ids[i]);
            }
        }

        info!("Batch inserted {} items", external_ids.len());
        Ok(external_ids)
    }

    pub async fn query(
        &self,
        mut vector: Vec<f32>,
        top_k: usize,
        ef: usize,
    ) -> Result<Vec<QueryHit>> {
        // Normalize query vector so HNSW L2 search is equivalent to cosine.
        normalize_in_place(&mut vector);
        trace!("Querying with top_k={}, ef={}", top_k, ef);

        let index_guard = self.index.read().await;
        if index_guard.enter_point.is_none() {
            return Ok(vec![]);
        }

        let mut scratch = SearchScratch::new(index_guard.nodes.len());
        let internal_ids = index_guard.search_with_scratch(&vector, top_k, ef, &mut scratch);

        // Deduplicate by chunk_id so we don’t return the same chunk multiple times.
        let mut by_chunk: HashMap<_, QueryHit> = HashMap::new();

        for node_id in internal_ids {
            let entry = {
                let map = self.idmap.read().await;
                map.get(node_id as usize).cloned()
            };

            let Some(MappingEntry { chunk_id, meta_id }) = entry else {
                continue;
            };

            let chunk = {
                let mut cs = self.chunks.write().await;
                cs.get(chunk_id)?
            };

            let metadata = {
                let mut ms = self.meta.write().await;
                ms.get(meta_id)?.data
            };

            let stored_vec = &index_guard.nodes[node_id as usize].embedding;
            let score = cosine_similarity(&vector, stored_vec);

            let hit = QueryHit {
                // For now, use chunk_id as external_id.
                // If you later store real external IDs in IdMap, plug them here.
                external_id: chunk_id.to_string(),
                score,
                chunk,
                metadata,
            };

            // Keep only the best score per chunk_id
            match by_chunk.get_mut(&chunk_id) {
                Some(existing) => {
                    if score > existing.score {
                        *existing = hit;
                    }
                }
                None => {
                    by_chunk.insert(chunk_id, hit);
                }
            }
        }

        let mut results: Vec<QueryHit> = by_chunk.into_values().collect();
        results.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        results.truncate(top_k);

        Ok(results)
    }

    /// Save snapshot:
    /// - HNSW → paged file
    /// - IdMap → MessagePack
    /// - TRUNCATE WAL
    pub async fn save_all(&self, dir: &str) -> Result<()> {
        tokio::fs::create_dir_all(dir).await.ok();

        let index_path = format!("{}/index.db", dir);
        let idmap_path = format!("{}/idmap.msgpack", dir);

        // HNSW snapshot
        {
            let idx = self.index.read().await;
            save_graph_paged(&idx, &index_path)?;
        }

        // IdMap snapshot
        {
            let map = self.idmap.read().await;
            map.save(&idmap_path)?;
        }

        // WAL is no longer needed after full snapshot → truncate
        {
            let mut wal = self.wal.write().await;
            wal.truncate()?;
        }

        Ok(())
    }

    /// Load snapshot if present AND replay WAL.
    ///
    /// Handles three cases:
    /// 1. First run (no snapshot, maybe empty WAL) → no-op or WAL-only.
    /// 2. Crash-before-snapshot → snapshot missing, replay WAL only.
    /// 3. Normal recovery → load snapshot, then apply WAL deltas.
    pub async fn load_all(&self, dir: &str) -> Result<()> {
        let index_path = format!("{}/index.db", dir);
        let idmap_path = format!("{}/idmap.msgpack", dir);

        let has_index = Path::new(&index_path).exists();
        let has_idmap = Path::new(&idmap_path).exists();

        // Load snapshot if complete
        if has_index && has_idmap {
            {
                let mut idx = self.index.write().await;
                *idx = load_graph_paged(&index_path)?;
            }
            {
                let mut map = self.idmap.write().await;
                *map = IdMap::load(&idmap_path)?;
            }
        }

        // --- WAL Recovery ---
        let wal_entries = {
            let mut wal = self.wal.write().await;
            wal.replay()?
        };

        if wal_entries.is_empty() {
            return Ok(());
        }

        // Apply each WAL entry
        for e in wal_entries {
            let internal_id = {
                // Lock both the HNSW and the inserter
                let mut idx = self.index.write().await;
                let mut ins = self.inserter.lock().await;

                // Normalize (idempotent)
                let mut emb = e.embedding.clone();
                normalize_in_place(&mut emb);

                ins.insert(&mut idx, emb)
            };

            // Update idmap after insertion
            let mut idmap = self.idmap.write().await;
            idmap.set(internal_id, e.chunk_id, e.meta_id);
        }

        Ok(())
    }
}

/// Cosine similarity utility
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
