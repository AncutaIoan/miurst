use anyhow::Result;
use miurst::pagestore::PageStore;
use miurst::format::PAGE_SIZE;
use rand::{Rng, SeedableRng};
use rand::rngs::StdRng;

/// Stress test: write + read 10,000 pages with random data
#[test]
fn test_page_stress() -> Result<()> {
    let path = "test_pagestore_stress.db";

    // Number of pages to test (tune up if needed)
    let num_pages: u32 = 10_000;

    // Create new page store
    let mut store = PageStore::create(path, num_pages)?;

    // Deterministic RNG to verify reproducible values
    let mut rng = StdRng::seed_from_u64(12345);

    // Keep a cache of the random payloads for later verification
    let mut expected_pages: Vec<Vec<u8>> = Vec::with_capacity(num_pages as usize);

    println!("Writing {} pages...", num_pages);

    for pid in 0..num_pages {
        // generate random data up to page body size
        let body_len = (PAGE_SIZE - 8).min(2000); // keep it light but variable
        let mut body = vec![0u8; body_len];
        for b in &mut body {
            *b = rng.random();
        }

        expected_pages.push(body.clone());
        store.write_page_body(pid, &body)?;
    }

    store.flush()?;

    println!("Reading back {} pages...", num_pages);

    let store = PageStore::open(path)?;

    // Reset RNG so we can reproduce expected pages
    let mut rng2 = StdRng::seed_from_u64(12345);

    for pid in 0..num_pages {
        let body = store.read_page_body(pid)?;

        // Recompute expected body
        let body_len = (PAGE_SIZE - 8).min(2000);
        let mut expected = vec![0u8; body_len];
        for b in &mut expected {
            *b = rng2.random();
        }

        // Only compare prefix (written data); rest is zero padding
        assert_eq!(
            &body[..body_len],
            &expected[..],
            "Mismatch at page {}",
            pid
        );
    }

    println!("Stress test OK!");

    Ok(())
}
