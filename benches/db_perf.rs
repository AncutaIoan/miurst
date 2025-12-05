use criterion::{criterion_group, criterion_main, Criterion, black_box};
use serde_json::json;
use rand::{rng, Rng};
use miurst::embedded_db::EmbeddedDB;

fn random_vec(dim: usize) -> Vec<f32> {
    let mut r = rng();
    (0..dim).map(|_| r.random::<f32>()).collect()
}

/// Set up a fresh DB in a temp bench folder
fn setup_db() -> EmbeddedDB {
    let _ = std::fs::remove_file("bench_chunks.db");
    let _ = std::fs::remove_file("bench_meta.db");
    let _ = std::fs::remove_file("bench_wal.log");
    let _ = std::fs::remove_dir_all("bench_snapshot");

    EmbeddedDB::new(
        16,               // M
        64,               // ef_construction
        "bench_chunks.db",
        "bench_meta.db",
        "bench_wal.log",
    ).unwrap()
}

pub fn bench_insert(c: &mut Criterion) {
    let rt = tokio::runtime::Runtime::new().unwrap();

    c.bench_function("insert 10k embeddings (128d, WAL)", |b| {
        b.iter(|| {
            rt.block_on(async {
                let db = setup_db();

                for _ in 0..10_000 {
                    let embedding = random_vec(128);
                    let meta = json!({"bench": true});
                    let txt = "hello world benchmark".to_string();

                    let _ = db.insert(embedding, txt.clone(), meta.clone()).await;
                }

                black_box(());
            });
        });
    });
}

pub fn bench_search(c: &mut Criterion) {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let db = setup_db();

    // preload 50k vectors
    rt.block_on(async {
        for _ in 0..50_000 {
            let embedding = random_vec(128);
            let meta = json!({});
            let txt = "benchmark doc".to_string();
            let _ = db.insert(embedding, txt, meta).await;
        }
    });

    let query = random_vec(128);

    c.bench_function("search k=10 ef=32", |b| {
        b.iter(|| {
            rt.block_on(async {
                let _ = db.query(query.clone(), 10, 32).await;
                black_box(());
            });
        });
    });

    c.bench_function("search k=10 ef=128", |b| {
        b.iter(|| {
            rt.block_on(async {
                let _ = db.query(query.clone(), 10, 128).await;
                black_box(());
            });
        });
    });

    c.bench_function("search k=10 ef=256", |b| {
        b.iter(|| {
            rt.block_on(async {
                let _ = db.query(query.clone(), 10, 256).await;
                black_box(());
            });
        });
    });
}

pub fn bench_snapshot(c: &mut Criterion) {
    let rt = tokio::runtime::Runtime::new().unwrap();

    // create db with 10k entries
    let db = setup_db();
    rt.block_on(async {
        for _ in 0..10_000 {
            let embedding = random_vec(128);
            let meta = json!({"bench":1});
            let txt = "snapshot doc".to_string();
            let _ = db.insert(embedding, txt, meta).await;
        }
    });

    c.bench_function("snapshot save (HNSW paged + idmap + truncate WAL)", |b| {
        b.iter(|| {
            rt.block_on(async {
                let _ = db.save_all("bench_snapshot").await;
                black_box(());
            });
        });
    });
}

criterion_group!(
    benches,
    bench_insert,
    bench_search,
    bench_snapshot
);
criterion_main!(benches);
