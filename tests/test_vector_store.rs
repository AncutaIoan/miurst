use miurst::vector_store::EmbeddedDB;
use serde_json::json;
use anyhow::Result;

#[tokio::test]
async fn test_vector_store_insert() -> Result<()> {
    let db = EmbeddedDB::new(16, 64);

    let id = db.insert(vec![1.0, 2.0, 3.0], json!({"key": "value"})).await;

    assert!(!id.is_empty());

    let results = db.query(vec![1.0, 2.0, 3.0], 1, 32).await;
    assert!(!results.is_empty());

    let (uuid, score, item) = &results[0];
    assert_eq!(uuid, &id);
    assert!(*score > 0.99);
    assert_eq!(item.metadata["key"], "value");

    Ok(())
}

#[tokio::test]
async fn test_vector_store_persistence() -> Result<()> {
    let db = EmbeddedDB::new(16, 64);

    let id_a = db.insert(vec![0.1, 0.2], json!({"page": 1})).await;
    let id_b = db.insert(vec![0.9, 0.8], json!({"page": 2})).await;

    db.save_all("test_db").await?;

    let db2 = EmbeddedDB::new(16, 64);
    db2.load_all("test_db").await?;

    let q = vec![0.1, 0.2];
    let results = db2.query(q.clone(), 1, 64).await;
    assert!(!results.is_empty(), "query returned no results");

    let (uuid, _score, item) = &results[0];

    // HNSW is approximate: top result must be one of the inserted ids
    assert!(
        uuid == &id_a || uuid == &id_b,
        "HNSW approximate search must return one of inserted IDs, got {}",
        uuid
    );

    // Check metadata corresponds to returned item
    if uuid == &id_a {
        assert_eq!(item.metadata["page"], 1);
    } else {
        assert_eq!(item.metadata["page"], 2);
    }

    Ok(())
}


#[tokio::test]
async fn test_vector_store_id_mapping() -> Result<()> {
    let db = EmbeddedDB::new(16, 64);

    let ids = vec![
        db.insert(vec![0.0, 1.0], json!({"i": 1})).await,
        db.insert(vec![1.0, 0.0], json!({"i": 2})).await,
        db.insert(vec![0.5, 0.5], json!({"i": 3})).await,
    ];

    let mapping = db.get_mapping().await;
    assert_eq!(mapping.len(), 3);

    assert_eq!(mapping[0], ids[0]);
    assert_eq!(mapping[1], ids[1]);
    assert_eq!(mapping[2], ids[2]);

    Ok(())
}
