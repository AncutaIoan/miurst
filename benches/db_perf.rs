use std::hint;
use criterion::{criterion_group, criterion_main, Criterion};
use serde_json::json;
use rand::{rng, Rng};
use std::time::Duration;
use miurst::embedded_db::EmbeddedDB;

// ------------ Helpers -----------------

fn random_vec(dim: usize) -> Vec<f32> {
    let mut r = rng();
    (0..dim).map(|_| r.random::<f32>()).collect()
}

/// Create DB ONCE (no repeated file churn)
fn setup_clean_db() -> EmbeddedDB {
    let _ = std::fs::remove_file("bench_chunks.db");
    let _ = std::fs::remove_file("bench_meta.db");
    let _ = std::fs::remove_file("bench_wal.log");
    let _ = std::fs::remove_dir_all("bench_snapshot");

    EmbeddedDB::new(
        16,
        64,
        "bench_chunks.db",
        "bench_meta.db",
        "bench_wal.log",
    ).expect("db create failed")
}

// ------------ Microbench: HNSW insert/search core ------------

pub fn bench_hnsw_insert(c: &mut Criterion) {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let db = setup_clean_db();

    // Warmup: stabilize allocator + CPU frequency
    rt.block_on(async {
        for _ in 0..200 {
            let _ = db.insert(random_vec(128), "warm".into(), json!({})).await;
        }
    });

    let mut group = c.benchmark_group("hnsw_insert");
    group.sample_size(10);                       // lower noise
    group.measurement_time(Duration::from_secs(20));

    group.bench_function("insert 10k vectors", |b| {
        b.to_async(&rt).iter(|| async {
            for _ in 0..10_000 {
                let emb = random_vec(128);
                let _ = db.insert(emb, "chunk".into(), json!({})).await;
            }
            hint::black_box(());
        });
    });

    group.finish();
}

pub fn bench_hnsw_search(c: &mut Criterion) {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let db = setup_clean_db();

    // preload the index once
    rt.block_on(async {
        for _ in 0..50_000 {
            let _ = db.insert(random_vec(128), "preload".into(), json!({})).await;
        }
    });

    let query = random_vec(128);

    let mut group = c.benchmark_group("hnsw_search");
    group.sample_size(40);
    group.measurement_time(Duration::from_secs(15));

    group.bench_function("search k=10 ef=32", |b| {
        b.to_async(&rt).iter(|| async {
            let _ = db.query(query.clone(), 10, 32).await;
            hint::black_box(());
        });
    });

    group.bench_function("search k=10 ef=128", |b| {
        b.to_async(&rt).iter(|| async {
            let _ = db.query(query.clone(), 10, 128).await;
            hint::black_box(());
        });
    });

    group.finish();
}

// ------------ Macrobench: full DB pipeline ------------

pub fn bench_snapshot(c: &mut Criterion) {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let db = setup_clean_db();

    // Preload database for realistic snapshot loads
    rt.block_on(async {
        for _ in 0..10_000 {
            let _ = db.insert(random_vec(128), "snap".into(), json!({})).await;
        }
    });

    c.bench_function("snapshot save (HNSW + idmap + WAL truncate)", |b| {
        b.to_async(&rt).iter(|| async {
            let _ = db.save_all("bench_snapshot").await;
            hint::black_box(());
        });
    });
}

criterion_group!(
    benches,
    bench_hnsw_insert,
    bench_hnsw_search,
    bench_snapshot
);
criterion_main!(benches);
