use criterion::{criterion_group, criterion_main, Criterion};
use miurst::pagestore::PageStore;
use miurst::format::PAGE_SIZE;
use rand::{Rng, SeedableRng};
use rand::rngs::StdRng;
use std::fs;

const N_PAGES: u32 = 50_000; // 50k pages → ~200MB test file

fn bench_write_pages(c: &mut Criterion) {
    c.bench_function("pagestore write 50k pages", |b| {
        b.iter(|| {
            let path = "bench_pagestore.db";
            let mut store = PageStore::create(path, N_PAGES).unwrap();

            let mut rng = StdRng::seed_from_u64(98765);

            let body_len = PAGE_SIZE - 8;
            let mut body = vec![0u8; body_len];

            for pid in 0..N_PAGES {
                // Fill body with random bytes
                rng.fill(&mut body[..100]); // only mutate first 100 bytes for speed
                store.write_page_body(pid, &body).unwrap();
            }

            store.flush().unwrap();

            // delete
            let _ = fs::remove_file(path);
        });
    });
}

fn bench_read_pages(c: &mut Criterion) {
    c.bench_function("pagestore read 50k pages", |b| {
        b.iter(|| {
            let path = "bench_pagestore_read.db";
            let mut store = PageStore::create(path, N_PAGES).unwrap();

            let mut rng = StdRng::seed_from_u64(777);

            // Pre-write some data
            let mut body = vec![0u8; PAGE_SIZE - 8];
            for pid in 0..N_PAGES {
                rng.fill(&mut body[..100]);
                store.write_page_body(pid, &body).unwrap();
            }
            store.flush().unwrap();

            // Benchmark reading
            let store_ro = miurst::pagestore::PageStoreRO::open(path).unwrap();
            for pid in 0..N_PAGES {
                let _ = store_ro.read_page_body(pid).unwrap();
            }

            // delete
            let _ = fs::remove_file(path);
        });
    });
}

criterion_group!(benches, bench_write_pages, bench_read_pages);
criterion_main!(benches);
