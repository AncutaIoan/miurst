use anyhow::Result;
use serde::{Serialize, Deserialize};
use std::{collections::HashMap, sync::Arc};
use tokio::sync::RwLock;
use uuid::Uuid;
use tokio::fs;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorItem {
    pub id: String,
    pub vector: Vec<f32>,
    pub metadata: serde_json::Value,
}

#[derive(Clone)]
pub struct VectorDB {
    inner: Arc<RwLock<HashMap<String, VectorItem>>>,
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

    /// Query top_k by cosine similarity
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
