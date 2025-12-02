mod vector_store;
mod hnsw;

use vector_store::VectorDB;
use serde_json::json;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let db = VectorDB::new();

    // Insert vectors
    db.insert(vec![1.0, 0.0, 0.0], json!({"text": "A"})).await;
    db.insert(vec![0.0, 1.0, 0.0], json!({"text": "B"})).await;
    db.insert(vec![1.0, 1.0, 0.0], json!({"text": "C"})).await;

    // Query
    let results = db.query(vec![0.9, 0.1, 0.0], 2).await;
    println!("Query results:");
    for (id, score, item) in results {
        println!("{}  score={:.3}  {:?}", id, score, item.metadata);
    }

    // Save database
    db.save("vectors.json").await?;

    // Load into a new instance
    let new_db = VectorDB::new();
    new_db.load("vectors.json").await?;

    println!("Loaded DB entries: {:?}", new_db.query(vec![1.0, 0.0, 0.0], 3).await);

    Ok(())
}
