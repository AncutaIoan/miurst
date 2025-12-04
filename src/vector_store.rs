use anyhow::Result;
use serde::{Serialize, Deserialize};
use std::{collections::HashMap, sync::Arc};
use tokio::sync::RwLock;
use tokio::fs;
use uuid::Uuid;

use crate::hnsw::{Graph, l2};

//
// Vector + metadata entry
//
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorItem {
    pub id: String,
    pub vector: Vec<f32>,
    pub metadata: serde_json::Value,
}

//
// Simple metadata store
//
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

    pub async fn insert(&self, vector: Vec<f32>, metadata: serde_json::Value) -> String {
        let id = Uuid::new_v4().to_string();

        let item = VectorItem {
            id: id.clone(),
            vector,
            metadata,
        };

        self.inner.write().await.insert(id.clone(), item);
        id
    }

    pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
        let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();

        if na == 0.0 || nb == 0.0 {
            return 0.0;
        }

        dot / (na * nb)
    }

    pub async fn save(&self, path: &str) -> Result<()> {
        let guard = self.inner.read().await;
        let json = serde_json::to_string_pretty(&*guard)?;
        fs::write(path, json).await?;
        Ok(())
    }

    pub async fn load(&self, path: &str) -> Result<()> {
        let txt = fs::read_to_string(path).await?;
        let parsed: HashMap<String, VectorItem> = serde_json::from_str(&txt)?;
        let mut guard = self.inner.write().await;
        *guard = parsed;
        Ok(())
    }
}

//
// ──────────────────────────────────────────────────────────
//   Embedded Vector DB: HNSW + metadata
// ──────────────────────────────────────────────────────────
//

#[derive(Clone)]
pub struct EmbeddedDB {
    pub store: VectorDB,
    index: Arc<RwLock<Graph>>,
    pub id_mapping: Arc<RwLock<Vec<String>>>,
}

impl EmbeddedDB {
    pub async fn get_mapping(&self) -> Vec<String> {
        self.id_mapping.read().await.clone()
    }
}


impl EmbeddedDB {
    pub fn new(m: usize, ef_construction: usize) -> Self {
        Self {
            store: VectorDB::new(),
            index: Arc::new(RwLock::new(Graph::new(m, ef_construction, l2))),
            id_mapping: Arc::new(RwLock::new(Vec::new())),
        }
    }

    //
    // INSERT
    //
    pub async fn insert(&self, vector: Vec<f32>, metadata: serde_json::Value) -> String {
        let id = self.store.insert(vector.clone(), metadata).await;

        let mut index = self.index.write().await;
        let mut map = self.id_mapping.write().await;

        let hnsw_id = index.insert(vector);

        if hnsw_id == map.len() {
            map.push(id.clone());
        } else if hnsw_id < map.len() {
            map[hnsw_id] = id.clone();
        } else {
            map.resize(hnsw_id + 1, String::new());
            map[hnsw_id] = id.clone();
        }

        id
    }

    //
    // QUERY
    //
    pub async fn query(
        &self,
        vector: Vec<f32>,
        top_k: usize,
        ef: usize,
    ) -> Vec<(String, f32, VectorItem)> {
        let index = self.index.read().await;

        if index.enter_point.is_none() {
            return Vec::new();
        }

        let mapping = self.id_mapping.read().await;
        let db = self.store.inner.read().await;

        let hnsw_ids = index.search(&vector, top_k, ef);

        let mut results: Vec<_> = hnsw_ids
            .into_iter()
            .filter_map(|nid| {
                let uuid = mapping.get(nid as usize)?;
                let item = db.get(uuid)?.clone();
                let score = VectorDB::cosine_similarity(&vector, &item.vector);
                Some((uuid.clone(), score, item))
            })
            .collect();

        results.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        results.truncate(top_k);
        results
    }

    //
    // SAVE index + mapping + metadata
    //
    pub async fn save_all(&self, dir: &str) -> Result<()> {
        if tokio::fs::metadata(dir).await.is_err() {
            tokio::fs::create_dir_all(dir).await?;
        }

        let index_path = format!("{}/index.bin", dir);
        let mapping_path = format!("{}/mapping.json", dir);
        let store_path = format!("{}/store.json", dir);

        self.index.read().await.save(&index_path).await?;
        self.store.save(&store_path).await?;

        let map = self.id_mapping.read().await;
        let json = serde_json::to_string_pretty(&*map)?;
        fs::write(&mapping_path, json).await?;

        Ok(())
    }

    //
    // LOAD index + mapping + metadata
    //
    pub async fn load_all(&self, dir: &str) -> Result<()> {
        let index_path = format!("{}/index.bin", dir);
        let mapping_path = format!("{}/mapping.json", dir);
        let store_path = format!("{}/store.json", dir);

        // Load index
        let loaded_graph = Graph::load(&index_path, l2).await?;
        *self.index.write().await = loaded_graph;

        // Load mapping
        let txt = fs::read_to_string(&mapping_path).await?;
        let parsed: Vec<String> = serde_json::from_str(&txt)?;
        *self.id_mapping.write().await = parsed;

        // Load metadata store
        self.store.load(&store_path).await?;

        Ok(())
    }
}
