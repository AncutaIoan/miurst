use criterion::{criterion_group, criterion_main, Criterion, black_box};
use futures::FutureExt;
use serde_json::json;
use rand::{rng, Rng};
use miurst::vector_store::EmbeddedDB;

fn random_vec(dim: usize) -> Vec<f32> {
    let mut rng = rng();
    (0..dim).map(|_| rng.random::<f32>()).collect()
}
fn bench_insert(c: &mut Criterion) {
    let db = EmbeddedDB::new(16, 64);

    let dim = 128;

    c.bench_function("insert 10k vectors (128d)", |b| {
        b.iter(|| {
            let v = random_vec(dim);
            db.insert(v, json!({})).now_or_never();
        });
    });
}

fn bench_search(c: &mut Criterion) {
    let db = EmbeddedDB::new(16, 64);

    // Preload 50k vectors
    for _ in 0..50_000 {
        let _ = futures::executor::block_on(
            db.insert(random_vec(128), json!({}))
        );
    }

    let query = random_vec(128);

    c.bench_function("search k=10 ef=32", |b| {
        b.iter(|| {
            let _ = futures::executor::block_on(
                db.query(query.clone(), 10, 32)
            );
        });
    });

    c.bench_function("search k=10 ef=128", |b| {
        b.iter(|| {
            let _ = futures::executor::block_on(
                db.query(query.clone(), 10, 128)
            );
        });
    });

    c.bench_function("search k=10 ef=256", |b| {
        b.iter(|| {
            let _ = futures::executor::block_on(
                db.query(query.clone(), 10, 256)
            );
        });
    });
}

fn bench_accuracy(c: &mut Criterion) {
    let db = EmbeddedDB::new(16, 64);

    // Two clusters
    for i in 0..20_000 {
        let _ = futures::executor::block_on(
            db.insert(vec![i as f32, 0.0], json!({}))
        );
    }
    for i in 0..20_000 {
        let _ = futures::executor::block_on(
            db.insert(vec![10000.0 + i as f32, 0.0], json!({}))
        );
    }

    let query = vec![10.0, 0.0];

    c.bench_function("accuracy ef sweep", |b| {
        b.iter(|| {
            for ef in [8, 16, 32, 64, 128, 256] {
                let r = futures::executor::block_on(
                    db.query(query.clone(), 1, ef)
                );
                black_box(r);
            }
        });
    });
}

criterion_group!(benches, bench_insert, bench_search, bench_accuracy);
criterion_main!(benches);
