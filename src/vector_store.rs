use anyhow::Result;
use serde::{Serialize, Deserialize};
use std::{collections::HashMap, sync::Arc};
use tokio::sync::RwLock;
use uuid::Uuid;
use tokio::fs;

// bring in your HNSW graph
use crate::hnsw::Graph;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorItem {
    pub id: String,
    pub vector: Vec<f32>,
    pub metadata: serde_json::Value,
}

#[derive(Clone)]
pub struct VectorDB {
    pub(crate) inner: Arc<RwLock<HashMap<String, VectorItem>>>,
}

impl VectorDB {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    /// Insert a vector + metadata
    pub async fn insert(
        &self,
        vector: Vec<f32>,
        metadata: serde_json::Value,
    ) -> String {
        let id = Uuid::new_v4().to_string();

        let item = VectorItem {
            id: id.clone(),
            vector,
            metadata,
        };

        self.inner.write().await.insert(id.clone(), item);
        id
    }

    /// Cosine similarity
    fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
        let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();

        if norm_a == 0.0 || norm_b == 0.0 {
            return 0.0;
        }

        dot / (norm_a * norm_b)
    }

    /// Brute-force query top_k by cosine similarity
    /// (still useful as a fallback / baseline)
    pub async fn query(&self, vector: Vec<f32>, top_k: usize)
                       -> Vec<(String, f32, VectorItem)>
    {
        let db = self.inner.read().await;

        let mut scored: Vec<(String, f32, VectorItem)> = db
            .values()
            .map(|item| {
                let score = Self::cosine_similarity(&vector, &item.vector);
                (item.id.clone(), score, item.clone())
            })
            .collect();

        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        scored.truncate(top_k);
        scored
    }

    /// Persist DB to JSON file
    pub async fn save(&self, path: &str) -> Result<()> {
        let db = self.inner.read().await;
        let json = serde_json::to_string_pretty(&*db)?;
        fs::write(path, json).await?;
        Ok(())
    }

    /// Load DB from JSON file
    pub async fn load(&self, path: &str) -> Result<()> {
        let text = fs::read_to_string(path).await?;
        let map: HashMap<String, VectorItem> = serde_json::from_str(&text)?;
        let mut db = self.inner.write().await;
        *db = map;
        Ok(())
    }
}

//
// ──────────────────────────────────────────────────────────
//   EmbeddedDB: VectorDB + HNSW index
// ──────────────────────────────────────────────────────────
//

#[derive(Clone)]
pub struct EmbeddedDB {
    /// Underlying storage of vectors + metadata
    pub store: VectorDB,
    /// HNSW index over the same vectors
    index: Arc<RwLock<Graph>>,
    /// Mapping from HNSW node id → UUID stored in `store`
    id_mapping: Arc<RwLock<Vec<String>>>,
}

impl EmbeddedDB {
    /// Create a new embedded DB with HNSW index.
    ///
    /// `m`  - max neighbors per layer (HNSW M)
    /// `ef_construction` - EF during index construction
    pub fn new(m: usize, ef_construction: usize) -> Self {
        // distance function for HNSW: L2 (squared Euclidean)
        fn l2(a: &[f32], b: &[f32]) -> f32 {
            a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
        }

        let graph = Graph::new(m, ef_construction, l2);

        Self {
            store: VectorDB::new(),
            index: Arc::new(RwLock::new(graph)),
            id_mapping: Arc::new(RwLock::new(Vec::new())),
        }
    }

    /// Insert a vector + metadata:
    /// 1. Store in `VectorDB`
    /// 2. Insert into HNSW
    /// 3. Record mapping hnsw_id → uuid
    pub async fn insert(
        &self,
        vector: Vec<f32>,
        metadata: serde_json::Value,
    ) -> String {
        // Clone the vector: one copy goes to metadata store,
        // the original goes into the HNSW graph.
        let for_store = vector.clone();

        // 1) store in VectorDB
        let id = self.store.insert(for_store, metadata).await;

        // 2) insert into HNSW index
        {
            let mut index = self.index.write().await;
            let mut mapping = self.id_mapping.write().await;

            let node_id = index.insert(vector);

            // In normal usage, node_id == mapping.len()
            if node_id == mapping.len() {
                mapping.push(id.clone());
            } else if node_id < mapping.len() {
                mapping[node_id] = id.clone();
            } else {
                // Shouldn't really happen, but just in case
                mapping.resize(node_id + 1, String::new());
                mapping[node_id] = id.clone();
            }
        }

        id
    }

    /// Approximate nearest neighbors:
    /// 1. Use HNSW to get candidate node IDs
    /// 2. Map to UUIDs
    /// 3. Look up items and score with cosine similarity
    pub async fn query(
        &self,
        vector: Vec<f32>,
        top_k: usize,
        ef: usize,
    ) -> Vec<(String, f32, VectorItem)> {
        // Snapshot of index + mapping
        let index_guard = self.index.read().await;

        if index_guard.enter_point.is_none() {
            // No data indexed yet
            return Vec::new();
        }

        let mapping_guard = self.id_mapping.read().await;

        // 1) HNSW ANN search (returns node IDs)
        let node_ids = index_guard.search(&vector, top_k, ef);
        drop(index_guard); // release read lock early

        // 2) Map node IDs → UUIDs
        let db_guard = self.store.inner.read().await;

        let mut results: Vec<(String, f32, VectorItem)> = node_ids
            .into_iter()
            .filter_map(|nid| {
                let uuid = mapping_guard.get(nid)?;
                let item = db_guard.get(uuid)?.clone();
                let score = VectorDB::cosine_similarity(&vector, &item.vector);
                Some((uuid.clone(), score, item))
            })
            .collect();

        // 3) Sort by score descending and truncate
        results.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        results.truncate(top_k);
        results
    }

    /// Save only the metadata store for now.
    /// (Index persistence can be added later.)
    pub async fn save_store(&self, path: &str) -> Result<()> {
        self.store.save(path).await
    }

    pub async fn load_store(&self, path: &str) -> Result<()> {
        self.store.load(path).await
    }
}
