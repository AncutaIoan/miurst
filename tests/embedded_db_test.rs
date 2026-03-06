use serde_json::json;
use anyhow::Result;
use miurst::embedded_db::{EmbeddedDB, BatchItem};

fn fake_embed(text: &str) -> Vec<f32> {
    let mut v: Vec<f32> =
        text.bytes().map(|b| b as f32 / 255.0).collect();
    v.resize(32, 0.0);
    v
}

#[tokio::test]
async fn test_embedded_db_insert_query() -> Result<()> {
    let chunk_file = "test_chunks.db";
    let meta_file  = "test_meta.db";
    let wal_file   = "test_wal.log";
    let snapshot   = "test_snapshot";

    // Clean previous test run
    let _ = std::fs::remove_file(chunk_file);
    let _ = std::fs::remove_file(meta_file);
    let _ = std::fs::remove_file(wal_file);
    let _ = std::fs::remove_dir_all(snapshot);

    let db = EmbeddedDB::new(16, 64, chunk_file, meta_file, wal_file)?;

    let text = "Rust is fast.";
    let emb = fake_embed(text);
    let meta = json!({ "m": 1 });

    db.insert(emb.clone(), text.to_string(), meta.clone()).await?;

    // Force WAL buffer flush before query (important!)
    {
        let mut wal = db.wal.write().await;
        wal.flush_buf()?;
    }

    // Now query
    let hits = db.query(emb.clone(), 5, 32).await?;
    assert!(!hits.is_empty());
    assert_eq!(hits[0].chunk, text);
    assert_eq!(hits[0].metadata, meta);

    // SAVE SNAPSHOT (flushes chunkstore + meta + WAL)
    db.save_all(snapshot).await?;

    // Reload fresh DB
    let db2 = EmbeddedDB::new(16, 64, chunk_file, meta_file, wal_file)?;
    db2.load_all(snapshot).await?;

    // Query again
    let hits2 = db2.query(emb.clone(), 5, 32).await?;
    assert!(!hits2.is_empty());
    assert_eq!(hits2[0].chunk, text);

    Ok(())
}

#[tokio::test]
async fn test_batch_insert() -> Result<()> {
    let chunk_file = "test_batch_chunks.db";
    let meta_file = "test_batch_meta.db";
    let wal_file = "test_batch_wal.log";

    // Clean
    let _ = std::fs::remove_file(chunk_file);
    let _ = std::fs::remove_file(meta_file);
    let _ = std::fs::remove_file(wal_file);

    let db = EmbeddedDB::new(16, 64, chunk_file, meta_file, wal_file)?;

    let items = vec![
        BatchItem {
            embedding: fake_embed("Hello world"),
            text_chunk: "Hello world".to_string(),
            metadata: json!({"type": "greeting"}),
        },
        BatchItem {
            embedding: fake_embed("Goodbye world"),
            text_chunk: "Goodbye world".to_string(),
            metadata: json!({"type": "farewell"}),
        },
    ];

    let ids = db.batch_insert(items).await?;
    assert_eq!(ids.len(), 2);

    // Query to verify
    let query_emb = fake_embed("Hello world");
    let hits = db.query(query_emb, 5, 32).await?;
    assert!(!hits.is_empty());
    assert_eq!(hits[0].chunk, "Hello world");

    Ok(())
}


#[tokio::test]
async fn test_embedded_db_wal_recovery() -> Result<()> {
    let chunk_file = "wal_chunks.db";
    let meta_file  = "wal_meta.db";
    let wal_file   = "wal_recovery.log";
    let snapshot   = "wal_snapshot"; // we will NOT create this

    // Clean up
    let _ = std::fs::remove_file(chunk_file);
    let _ = std::fs::remove_file(meta_file);
    let _ = std::fs::remove_file(wal_file);
    let _ = std::fs::remove_dir_all(snapshot);

    // Insert data (NO snapshot)
    {
        let db = EmbeddedDB::new(16, 64, chunk_file, meta_file, wal_file)?;
        let text = "WAL keeps me safe.";
        let emb = fake_embed(text);
        let meta = json!({ "tag": "wal-test" });

        db.insert(emb.clone(), text.to_string(), meta.clone()).await?;

        // Flush WAL buffer before "crash"
        let mut wal = db.wal.write().await;
        wal.flush_buf()?;
    }

    // Reopen DB → should replay WAL
    let db2 = EmbeddedDB::new(16, 64, chunk_file, meta_file, wal_file)?;
    db2.load_all(snapshot).await?;

    // Query using same embedding
    let emb = fake_embed("WAL keeps me safe.");
    let hits = db2.query(emb.clone(), 5, 32).await?;

    assert!(
        !hits.is_empty(),
        "Expected results recovered from WAL-only path"
    );
    assert!(hits[0].chunk.contains("WAL keeps me safe"));

    Ok(())
}


#[tokio::test]
async fn test_embedded_db_wal_truncate() -> Result<()> {
    let chunk_file = "truncate_chunks.db";
    let meta_file  = "truncate_meta.db";
    let wal_file   = "truncate.log";
    let snapshot   = "truncate_snapshot";

    // Cleanup
    let _ = std::fs::remove_file(chunk_file);
    let _ = std::fs::remove_file(meta_file);
    let _ = std::fs::remove_file(wal_file);
    let _ = std::fs::remove_dir_all(snapshot);

    let db = EmbeddedDB::new(16, 64, chunk_file, meta_file, wal_file)?;

    let emb = fake_embed("test WAL truncate");
    db.insert(emb.clone(), "test WAL truncate".into(), json!({})).await?;

    // Flush WAL buffer so file is non-zero
    {
        let mut wal = db.wal.write().await;
        wal.flush_buf()?;
    }

    // WAL should NOT be empty before snapshot
    let wal_size_before = std::fs::metadata(wal_file)?.len();
    assert!(wal_size_before > 0, "WAL should contain entries");

    // Save snapshot → WAL flushed & truncated
    db.save_all(snapshot).await?;

    drop(db);

    // Now check file size
    let wal_size_after = std::fs::metadata(wal_file)?.len();
    assert_eq!(wal_size_after, 0, "WAL must be truncated after snapshot");

    Ok(())
}
