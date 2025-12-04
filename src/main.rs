mod vector_store;
mod hnsw;

use serde_json::json;
use crate::vector_store::EmbeddedDB;

#[tokio::main]
async fn main() {
    let db = EmbeddedDB::new(16, 64);

    // insert
    let id = db.insert(vec![0.1, 0.9, 0.3], json!({"doc_id": 123})).await;
    println!("Inserted item with id: {}", id);

    // query
    let query_vec = vec![0.1, 0.8, 0.25];
    let results = db.query(query_vec, 5, 64).await;

    for (id, score, item) in results {
        println!("Hit: {} (score = {}), metadata = {}", id, score, item.metadata);
    }
}