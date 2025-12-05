use criterion::{criterion_group, criterion_main, Criterion};
use miurst::pagestore::PageStore;
use miurst::format::{PAGE_SIZE};
use rand::{rng, Rng};
use std::time::Duration;

fn random_page() -> Vec<u8> {
    let mut rng = rng();
    (0..PAGE_SIZE - 8)
        .map(|_| rng.random::<u8>())
        .collect()
}

fn bench_write_pages(c: &mut Criterion) {
    let mut store = PageStore::create("bench_pages.db", 50_000).unwrap();

    c.bench_function("pagestore write 50k pages", |b| {
        b.iter(|| {
            for pid in 0..50_000u32 {
                let body = random_page();
                store.write_page_body(pid, &body).unwrap();
            }
        });
    });
}

fn bench_read_pages(c: &mut Criterion) {
    let mut store = PageStore::create("bench_pages_read.db", 50_000).unwrap();

    // Prewrite pages
    for pid in 0..50_000u32 {
        let body = random_page();
        store.write_page_body(pid, &body).unwrap();
    }
    store.flush().unwrap();

    let ro = miurst::pagestore::PageStoreRO::open("bench_pages_read.db").unwrap();

    c.bench_function("pagestore read 50k pages", |b| {
        b.iter(|| {
            for pid in 0..50_000u32 {
                let _ = ro.page_body(pid).unwrap();
            }
        });
    });
}

fn configure_criterion() -> Criterion {
    Criterion::default()
        .sample_size(10)
        .measurement_time(Duration::from_secs(15))
}


criterion_group! {
    name = benches;
    config = configure_criterion();
    targets =
        bench_write_pages,
        bench_read_pages
}

criterion_main!(benches);
