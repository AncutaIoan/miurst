use std::hint;
use criterion::{Criterion, criterion_group, criterion_main};
use rand::{Rng, rng};
use serde_json::json;
use tokio::runtime::Runtime;

use miurst::embedded_db::EmbeddedDB;

// -------------------------------------------------------------
// Helpers
// -------------------------------------------------------------

fn random_vec(dim: usize) -> Vec<f32> {
    let mut rng = rng();
    (0..dim).map(|_| rng.random::<f32>()).collect()
}

fn fresh_db() -> EmbeddedDB {
    // Delete files every time
    let _ = std::fs::remove_file("bench_chunks.db");
    let _ = std::fs::remove_file("bench_meta.db");
    let _ = std::fs::remove_file("bench_wal.log");

    EmbeddedDB::new(16, 64, "bench_chunks.db", "bench_meta.db", "bench_wal.log").expect("db")
}

// -------------------------------------------------------------
// INSERT (bulk 10k)
// -------------------------------------------------------------

fn bench_insert(c: &mut Criterion) {
    let rt = Runtime::new().unwrap();

    c.bench_function("insert 10k vectors (128d, WAL)", |b| {
        b.iter(|| {
            let db = fresh_db();

            rt.block_on(async {
                for _ in 0..10_000 {
                    let v = random_vec(128);
                    db.insert(v, "chunk".into(), json!({"b":1})).await.unwrap();
                }
            });

            hint::black_box(());
        });
    });
}

// -------------------------------------------------------------
// SEARCH
// -------------------------------------------------------------

fn bench_search(c: &mut Criterion) {
    let rt = Runtime::new().unwrap();
    let db = fresh_db();

    // Build a fixed DB once, outside benchmark hot path
    rt.block_on(async {
        for _ in 0..50_000 {
            db.insert(random_vec(128), "hello".into(), json!({}))
                .await
                .unwrap();
        }
    });

    // Fixed query
    let query = random_vec(128);

    c.bench_function("search k=10 ef=32", |b| {
        b.iter(|| {
            rt.block_on(async {
                let _ = db.query(query.clone(), 10, 32).await.unwrap();
            });
        });
    });

    c.bench_function("search k=10 ef=128", |b| {
        b.iter(|| {
            rt.block_on(async {
                let _ = db.query(query.clone(), 10, 128).await.unwrap();
            });
        });
    });

    c.bench_function("search k=10 ef=256", |b| {
        b.iter(|| {
            rt.block_on(async {
                let _ = db.query(query.clone(), 10, 256).await.unwrap();
            });
        });
    });
}

// -------------------------------------------------------------
// ACCURACY (no heavy I/O)
// -------------------------------------------------------------

fn bench_accuracy(c: &mut Criterion) {
    let rt = Runtime::new().unwrap();
    let db = fresh_db();

    rt.block_on(async {
        for i in 0..20_000 {
            db.insert(vec![i as f32, 0.0], "c".into(), json!({}))
                .await
                .unwrap();
        }
        for i in 0..20_000 {
            db.insert(vec![10_000.0 + i as f32, 0.0], "c".into(), json!({}))
                .await
                .unwrap();
        }
    });

    let query = vec![10.0, 0.0];

    c.bench_function("accuracy ef sweep", |b| {
        b.iter(|| {
            for &ef in &[8, 16, 32, 64, 128, 256] {
                let _ = rt.block_on(async { db.query(query.clone(), 1, ef).await.unwrap() });
            }
        });
    });
}

// -------------------------------------------------------------
criterion_group!(benches, bench_insert, bench_search, bench_accuracy);
criterion_main!(benches);
