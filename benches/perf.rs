use criterion::{criterion_group, criterion_main, Criterion, black_box};
use rand::{rng, Rng};
use serde_json::json;
use futures::executor::block_on;

use miurst::embedded_db::EmbeddedDB;

// -------------------------------------------------------------
// Helpers
// -------------------------------------------------------------
fn random_vec(dim: usize) -> Vec<f32> {
    let mut rng = rng();
    (0..dim).map(|_| rng.random::<f32>()).collect()
}

/// Create a fresh EmbeddedDB for benchmarking, using temp paths.
fn new_temp_db() -> EmbeddedDB {
    EmbeddedDB::new(
        16,
        64,
        "bench_chunks.db",
        "bench_meta.db",
        "bench_wal.log",

    ).expect("failed to create EmbeddedDB")
}

// -------------------------------------------------------------
// BENCH: INSERT
// -------------------------------------------------------------
fn bench_insert(c: &mut Criterion) {
    let db = new_temp_db();
    let dim = 128;

    c.bench_function("insert 10k vectors (128d)", |b| {
        b.iter(|| {
            let v = random_vec(dim);

            // insert now expects: embedding, text chunk, metadata
            let _ = block_on(db.insert(
                v,
                "test chunk".to_string(),
                json!({ "bench": true })
            ));
        });
    });
}

// -------------------------------------------------------------
// BENCH: SEARCH
// -------------------------------------------------------------
fn bench_search(c: &mut Criterion) {
    let db = new_temp_db();

    // Pre-load 50k vectors
    for _ in 0..50_000 {
        let _ = block_on(db.insert(
            random_vec(128),
            "hello world".to_string(),
            json!({})
        ));
    }

    let query = random_vec(128);

    c.bench_function("search k=10 ef=32", |b| {
        b.iter(|| {
            let _ = block_on(
                db.query(query.clone(), 10, 32)
            );
        });
    });

    c.bench_function("search k=10 ef=128", |b| {
        b.iter(|| {
            let _ = block_on(
                db.query(query.clone(), 10, 128)
            );
        });
    });

    c.bench_function("search k=10 ef=256", |b| {
        b.iter(|| {
            let _ = block_on(
                db.query(query.clone(), 10, 256)
            );
        });
    });
}

// -------------------------------------------------------------
// BENCH: ACCURACY
// -------------------------------------------------------------
fn bench_accuracy(c: &mut Criterion) {
    let db = new_temp_db();

    // Two 20k clusters
    for i in 0..20_000 {
        let _ = block_on(
            db.insert(vec![i as f32, 0.0], i.to_string(), json!({}))
        );
    }
    for i in 0..20_000 {
        let _ = block_on(
            db.insert(vec![10000.0 + i as f32, 0.0], i.to_string(), json!({}))
        );
    }

    let query = vec![10.0, 0.0];

    c.bench_function("accuracy ef sweep", |b| {
        b.iter(|| {
            for ef in [8, 16, 32, 64, 128, 256] {
                let r = block_on(
                    db.query(query.clone(), 1, ef)
                );
                black_box(r);
            }
        });
    });
}

// -------------------------------------------------------------
criterion_group!(
    benches,
    bench_insert,
    bench_search,
    bench_accuracy
);
criterion_main!(benches);
