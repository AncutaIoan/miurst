use anyhow::{Result, bail};
use miurst::pagestore::PageStoreRO;
use miurst::format::*;
use miurst::index_loader::load_graph_paged;

use std::env;

/// Hex dump helper (short)
fn hex_dump(bytes: &[u8], width: usize) {
    for chunk in bytes.chunks(width) {
        for b in chunk {
            print!("{:02X} ", b);
        }
        println!();
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        bail!("Usage: dump_index <path_to_index.db>");
    }

    let path = &args[1];
    println!("=== Miurst Index Debug Viewer ===");
    println!("File: {}\n", path);

    //
    // Load graph using your loader
    //
    let graph = load_graph_paged(path)?;

    println!("Superblock:");
    println!("  M:                 {}", graph.m);
    println!("  ef_construction:   {}", graph.ef_construction);
    println!("  max_level:         {}", graph.max_level);
    println!("  enter_point:       {:?}", graph.enter_point);
    println!("  node_count:        {}", graph.nodes.len());
    println!();

    //
    // Dump first few nodes
    //
    for (i, n) in graph.nodes.iter().enumerate().take(10) {
        println!("Node {i}:");
        println!("  embedding dims: {}", n.embedding.len());
        println!("  levels: {}", n.adj_list.len());

        for (lvl, neigh) in n.adj_list.iter().enumerate() {
            println!("    L{lvl}: {} neighbors", neigh.len());
        }

        // Optional vector dump
        println!("  first 5 dims: {:?}", &n.embedding[..5.min(n.embedding.len())]);
        println!();
    }

    //
    // Low-level page debugging
    //
    let ro = PageStoreRO::open(path)?;
    println!("Total pages: {}\n", ro.get_num_pages());

    println!("Page 0 header + first bytes of body:");
    {
        let body = ro.page_body(0)?;
        let sb_slice = &body[..std::mem::size_of::<Superblock>()];
        hex_dump(sb_slice, 16);
    }

    println!("\nDone.");
    Ok(())
}
