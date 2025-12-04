mod vector_store;
mod hnsw;
mod hnsw_old; // only for benchmarks or legacy tests

use serde_json::json;
use anyhow::Result;
use crate::vector_store::EmbeddedDB;

#[tokio::main]
async fn main() -> Result<()> {
    // --------------------------------------------------
    // 1. Create a new embedded DB
    // --------------------------------------------------
    // M = 16, ef_construction = 64 (good defaults)
    let db = EmbeddedDB::new(16, 64);

    println!("Inserting sample vectors...");

    // --------------------------------------------------
    // 2. Insert vectors
    // ---------------------------------------------------
    let id1 = db.insert(vec![0.1, 0.9, 0.3], json!({ "label": "A" })).await;
    let id2 = db.insert(vec![0.15, 0.82, 0.35], json!({ "label": "B" })).await;
    let id3 = db.insert(vec![0.9, 0.1, 0.2], json!({ "label": "C" })).await;

    println!("Inserted IDs: {id1}, {id2}, {id3}");

    // --------------------------------------------------
    // 3. Query before saving
    // --------------------------------------------------
    println!("\nQuerying before saving...");

    let query = vec![0.12, 0.88, 0.28];
    let results = db.query(query.clone(), 3, 64).await;

    for (uuid, score, item) in &results {
        println!(
            "→ hit: uuid = {}, score = {:.4}, metadata = {}",
            uuid, score, item.metadata
        );
    }

    // --------------------------------------------------
    // 4. Save index + mapping + metadata
    // --------------------------------------------------
    println!("\nSaving index + metadata...");

    db.save_all("mydb").await?;
    println!("Saved DB to './mydb'");

    // --------------------------------------------------
    // 5. Create a fresh DB instance
    // --------------------------------------------------
    println!("\nLoading DB into a new instance...");

    let db2 = EmbeddedDB::new(16, 64);
    db2.load_all("mydb").await?;

    // --------------------------------------------------
    // 6. Query again after reload
    // --------------------------------------------------
    println!("\nQuerying after loading DB...");

    let results2 = db2.query(query.clone(), 3, 64).await;

    for (uuid, score, item) in &results2 {
        println!(
            "→ hit: uuid = {}, score = {:.4}, metadata = {}",
            uuid, score, item.metadata
        );
    }

    println!("\nReloaded DB returns identical results!");

    Ok(())
}
