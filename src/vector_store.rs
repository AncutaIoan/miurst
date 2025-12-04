use anyhow::Result;
use serde::{Serialize, Deserialize};
use std::{collections::HashMap, sync::Arc};
use tokio::sync::RwLock;
use tokio::fs;
use uuid::Uuid;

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

    fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
        let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm_a == 0.0 || norm_b == 0.0 {
            return 0.0;
        }
        dot / (norm_a * norm_b)
    }

    pub async fn save(&self, path: &str) -> Result<()> {
        let db = self.inner.read().await;
        let json = serde_json::to_string_pretty(&*db)?;
        fs::write(path, json).await?;
        Ok(())
    }

    pub async fn load(&self, path: &str) -> Result<()> {
        let txt = fs::read_to_string(path).await?;
        let map: HashMap<String, VectorItem> = serde_json::from_str(&txt)?;
        let mut db = self.inner.write().await;
        *db = map;
        Ok(())
    }
}

//
// ──────────────────────────────────────────────────────────
//   Embedded Vector DB (HNSW + metadata)
// ──────────────────────────────────────────────────────────
//

#[derive(Clone)]
pub struct EmbeddedDB {
    pub store: VectorDB,
    index: Arc<RwLock<Graph>>,
    id_mapping: Arc<RwLock<Vec<String>>>,
}

impl EmbeddedDB {
    pub fn new(m: usize, ef_construction: usize) -> Self {
        fn l2(a: &[f32], b: &[f32]) -> f32 {
            a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
        }

        Self {
            store: VectorDB::new(),
            index: Arc::new(RwLock::new(Graph::new(m, ef_construction, l2))),
            id_mapping: Arc::new(RwLock::new(Vec::new())),
        }
    }

    pub async fn insert(
        &self,
        vector: Vec<f32>,
        metadata: serde_json::Value,
    ) -> String {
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

        let node_ids = index.search(&vector, top_k, ef);

        let mut results: Vec<_> = node_ids.into_iter().filter_map(|nid| {
            let uuid = mapping.get(nid)?;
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
    // Persistence
    //

    pub async fn save_index(&self, path: &str) -> Result<()> {
        let index = self.index.read().await;
        index.save(path).await
    }

    pub async fn load_index(&self, path: &str) -> Result<()> {
        fn l2(a: &[f32], b: &[f32]) -> f32 {
            a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
        }

        let loaded = Graph::load(path, l2).await?;
        let mut index = self.index.write().await;
        *index = loaded;
        Ok(())
    }

    pub async fn save_mapping(&self, path: &str) -> Result<()> {
        let map = self.id_mapping.read().await;
        let json = serde_json::to_string_pretty(&*map)?;
        fs::write(path, json).await?;
        Ok(())
    }

    pub async fn load_mapping(&self, path: &str) -> Result<()> {
        let txt = fs::read_to_string(path).await?;
        let v: Vec<String> = serde_json::from_str(&txt)?;
        let mut map = self.id_mapping.write().await;
        *map = v;
        Ok(())
    }

    pub async fn save_all(&self, dir: &str) -> Result<()> {
        // Ensure directory exists
        if tokio::fs::metadata(dir).await.is_err() {
            tokio::fs::create_dir_all(dir).await?;
        }

        self.save_index(&format!("{}/index.json", dir)).await?;
        self.save_mapping(&format!("{}/mapping.json", dir)).await?;
        self.store.save(&format!("{}/store.json", dir)).await?;
        Ok(())
    }


    pub async fn load_all(&self, dir: &str) -> Result<()> {
        // Optional: ensure directory exists
        if tokio::fs::metadata(dir).await.is_err() {
            anyhow::bail!("Database directory '{}' does not exist", dir);
        }

        self.load_index(&format!("{}/index.json", dir)).await?;
        self.load_mapping(&format!("{}/mapping.json", dir)).await?;
        self.store.load(&format!("{}/store.json", dir)).await?;
        Ok(())
    }

}
