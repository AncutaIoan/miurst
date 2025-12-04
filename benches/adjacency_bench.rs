use criterion::{criterion_group, criterion_main, Criterion};
use rand::{Rng, rng};
use miurst::{hnsw, hnsw_old};

// Cross-platform memory usage
#[cfg(windows)]
fn process_memory_kb() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    unsafe {
        let mut counters: PROCESS_MEMORY_COUNTERS = std::mem::zeroed();
        let size = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;

        if K32GetProcessMemoryInfo(
            GetCurrentProcess(),
            &mut counters as *mut _ as _,
            size,
        ) != 0 {
            (counters.WorkingSetSize / 1024) as u64
        } else {
            0
        }
    }
}

#[cfg(not(windows))]
fn process_memory_kb() -> u64 {
    use sysinfo::{System, SystemExt, ProcessExt};
    let mut sys = System::new_all();
    sys.refresh_processes();
    sys.process(sysinfo::get_current_pid().unwrap())
        .map(|p| p.memory())
        .unwrap_or(0)
}

// -------------------------

fn random_vec(dim: usize) -> Vec<f32> {
    let mut rng = rng();
    (0..dim).map(|_| rng.random::<f32>()).collect()
}

fn configure() -> Criterion {
    Criterion::default()
        .sample_size(20)
        .measurement_time(std::time::Duration::from_secs(6))
}

const DIM: usize = 128;
const COUNT: usize = 10_000;

// -------------------------
// Memory reporting
// -------------------------

fn memory_report() {
    let before_usize = process_memory_kb();
    {
        let mut g = hnsw_old::Graph::new(16, 64, hnsw_old::l2);
        for _ in 0..COUNT {
            g.insert(random_vec(DIM));
        }
        drop(g);
    }
    let after_usize = process_memory_kb();

    let before_u32 = process_memory_kb();
    {
        let mut g = hnsw::Graph::new(16, 64, hnsw::l2);
        for _ in 0..COUNT {
            g.insert(random_vec(DIM));
        }
        drop(g);
    }
    let after_u32 = process_memory_kb();

    let usize_mb = (after_usize - before_usize) as f64 / 1024.0;
    let u32_mb = (after_u32 - before_u32) as f64 / 1024.0;

    let saved = usize_mb - u32_mb;
    let pct = if usize_mb > 0.0 {
        (saved / usize_mb) * 100.0
    } else {
        0.0
    };

    println!("\n============== MEMORY REPORT ==============");
    println!("usize adjacency: {:>8.2} MB", usize_mb);
    println!("u32 adjacency:   {:>8.2} MB", u32_mb);
    println!("saved:           {:>8.2} MB ({:.2}% saved)", saved, pct);
    println!("===========================================\n");
}

// -------------------------
// Benchmarks
// -------------------------

fn bench_insert_usize(c: &mut Criterion) {
    c.bench_function("insert 10k (usize adjacency)", |b| {
        b.iter(|| {
            let mut g = hnsw_old::Graph::new(16, 64, hnsw_old::l2);
            for _ in 0..COUNT {
                g.insert(random_vec(DIM));
            }
        });
    });
}

fn bench_insert_u32(c: &mut Criterion) {
    c.bench_function("insert 10k (u32 adjacency)", |b| {
        b.iter(|| {
            let mut g = hnsw::Graph::new(16, 64, hnsw::l2);
            for _ in 0..COUNT {
                g.insert(random_vec(DIM));
            }
        });
    });
}

// -------------------------

fn benches_with_setup() {
    memory_report();
    benches();
}

criterion_group! {
    name = benches;
    config = configure();
    targets =
        bench_insert_usize,
        bench_insert_u32,
}

criterion_main!(benches_with_setup);
