// src/index_builder.rs
//
// Build a paged + mmap-friendly index.db file from an in-memory Graph.
//

use anyhow::Result;

use crate::format::{
    Superblock,
    NodeRecord,
    PAGE_SIZE,
    PAGE_HEADER_SIZE,
    node_records_per_page,
    node_table_pages_for_nodes,
};
use crate::pagestore::PageStore;
use crate::hnsw::Graph;

/// Save the given in-memory HNSW graph into a paged index file.
///
/// This writes to `<path>.tmp` first and then atomically renames to `path`,
/// giving you crash-safe snapshot semantics.
pub fn save_graph_paged(graph: &Graph, path: &str) -> Result<()> {
    let node_count = graph.nodes.len();
    if node_count == 0 {
        // create an empty index file (one page with superblock)
        let tmp = format!("{}.tmp", path);
        let mut store = PageStore::create(&tmp, 1)?;
        let mut sb = Superblock::new_empty();
        sb.node_count = 0;
        sb.max_level = graph.max_level;
        sb.enter_point = graph.enter_point.map(|id| id as i32).unwrap_or(-1);

        let body = superblock_to_body(&sb);
        store.write_page_body(0, &body)?;
        store.flush()?;
        std::fs::rename(tmp, path)?;
        return Ok(());
    }

    // Infer dims from first embedding
    let dims = graph.nodes[0].embedding.len() as u32;

    let node_table_pages = node_table_pages_for_nodes(node_count);
    let node_table_pages_u32 = node_table_pages as u32;

    // Vector slab: one dense block: node_count * dims * 4 bytes
    let vec_bytes_total =
        node_count as u64 * dims as u64 * std::mem::size_of::<f32>() as u64;

    // Body per page = PAGE_SIZE - header
    let body_size = (PAGE_SIZE - PAGE_HEADER_SIZE) as u64;
    let vec_slab_pages =
        ((vec_bytes_total + body_size - 1) / body_size) as u32;

    // Adjacency slab: count how many u32 entries we need total
    let mut total_adj_entries: u64 = 0;
    for node in &graph.nodes {
        // encoding: for each level: [count, neighbors...]
        let mut entries = 0u64;
        for level_list in &node.adj_list {
            entries += 1; // count
            entries += level_list.len() as u64;
        }
        total_adj_entries += entries;
    }
    let adj_bytes_total =
        total_adj_entries * std::mem::size_of::<u32>() as u64;
    let adj_slab_pages =
        ((adj_bytes_total + body_size - 1) / body_size) as u32;

    // Page layout:
    //  page 0: superblock
    //  next node_table_pages: node table
    //  next vec_slab_pages: vector slab
    //  next adj_slab_pages: adjacency slab
    let node_table_start = 1u32;
    let vec_slab_start = node_table_start + node_table_pages_u32;
    let adj_slab_start = vec_slab_start + vec_slab_pages;

    let total_pages =
        1 + node_table_pages_u32 + vec_slab_pages + adj_slab_pages;

    // Build superblock
    let mut sb = Superblock::new_empty();
    sb.dims = dims;
    sb.m = graph.m as u32;
    sb.ef_construction = graph.ef_construction as u32;
    sb.max_level = graph.max_level;
    sb.enter_point = graph.enter_point.map(|id| id as i32).unwrap_or(-1);
    sb.node_count = node_count as u32;
    sb.node_table_start = node_table_start;
    sb.node_table_pages = node_table_pages_u32;
    sb.vec_slab_start = vec_slab_start;
    sb.vec_slab_pages = vec_slab_pages;
    sb.adj_slab_start = adj_slab_start;
    sb.adj_slab_pages = adj_slab_pages;
    sb.distance_type = 0; // 0 = L2

    let tmp_path = format!("{}.tmp", path);
    let mut store = PageStore::create(&tmp_path, total_pages)?;

    //
    // Write superblock
    //
    let sb_body = superblock_to_body(&sb);
    store.write_page_body(0, &sb_body)?;

    //
    // Build NodeRecords + vector slab + adjacency slab.
    // We'll accumulate slabs in memory first (for simplicity),
    // then write them page by page.
    //

    let node_rec_size = std::mem::size_of::<NodeRecord>();
    let per_page = node_records_per_page();

    let mut node_records: Vec<NodeRecord> = Vec::with_capacity(node_count);

    // Vector slab buffer
    let vec_slab_bytes = vec_bytes_total as usize;
    let mut vec_slab = vec![0u8; vec_slab_bytes];
    let mut next_vec_offset: u64 = 0;

    // Adjacency slab buffer
    let adj_slab_bytes = adj_bytes_total as usize;
    let mut adj_slab = vec![0u8; adj_slab_bytes];
    let mut next_adj_offset: u64 = 0;

    // Fill vector + adjacency slabs and node records
    for (node_id, node) in graph.nodes.iter().enumerate() {
        // ---- Vectors ----
        let vec_offset = next_vec_offset;
        let floats = &node.embedding;
        let bytes = unsafe {
            std::slice::from_raw_parts(
                floats.as_ptr() as *const u8,
                floats.len() * std::mem::size_of::<f32>(),
            )
        };
        let start = next_vec_offset as usize;
        let end = start + bytes.len();
        vec_slab[start..end].copy_from_slice(bytes);
        next_vec_offset += bytes.len() as u64;

        // ---- Adjacency ----
        let adj_offset = next_adj_offset;
        let mut adj_entries_u32: Vec<u32> = Vec::new();

        for level_list in &node.adj_list {
            let cnt = level_list.len() as u32;
            adj_entries_u32.push(cnt);
            adj_entries_u32.extend(level_list.iter().copied());
        }

        let adj_len = adj_entries_u32.len() as u32;

        let bytes = unsafe {
            std::slice::from_raw_parts(
                adj_entries_u32.as_ptr() as *const u8,
                adj_entries_u32.len() * std::mem::size_of::<u32>(),
            )
        };
        let start = next_adj_offset as usize;
        let end = start + bytes.len();
        adj_slab[start..end].copy_from_slice(bytes);
        next_adj_offset += bytes.len() as u64;

        let level = node.adj_list.len().saturating_sub(1) as u8;

        node_records.push(NodeRecord {
            vec_offset,
            adj_offset,
            adj_len,
            level,
            _pad: [0; 3],
        });
    }

    //
    // Write node table pages
    //
    for page_i in 0..node_table_pages {
        let pid = node_table_start + page_i as u32;
        let mut body = vec![0u8; PAGE_SIZE - PAGE_HEADER_SIZE];

        let start_idx = page_i * per_page;
        let end_idx = ((page_i + 1) * per_page).min(node_records.len());

        for (i, rec) in node_records[start_idx..end_idx].iter().enumerate() {
            let dst_off = i * node_rec_size;
            let src_bytes = unsafe {
                std::slice::from_raw_parts(
                    rec as *const NodeRecord as *const u8,
                    node_rec_size,
                )
            };
            body[dst_off..dst_off + node_rec_size].copy_from_slice(src_bytes);
        }

        store.write_page_body(pid, &body)?;
    }

    //
    // Write vector slab pages
    //
    let mut remaining = &vec_slab[..];
    for page_i in 0..vec_slab_pages {
        let pid = vec_slab_start + page_i;
        let chunk_len = (PAGE_SIZE - PAGE_HEADER_SIZE).min(remaining.len());
        let chunk = &remaining[..chunk_len];
        store.write_page_body(pid, chunk)?;
        remaining = &remaining[chunk_len..];
    }

    //
    // Write adjacency slab pages
    //
    let mut remaining = &adj_slab[..];
    for page_i in 0..adj_slab_pages {
        let pid = adj_slab_start + page_i;
        let chunk_len = (PAGE_SIZE - PAGE_HEADER_SIZE).min(remaining.len());
        let chunk = &remaining[..chunk_len];
        store.write_page_body(pid, chunk)?;
        remaining = &remaining[chunk_len..];
    }

    store.flush()?;
    std::fs::rename(tmp_path, path)?;

    Ok(())
}

// Helper to encode Superblock into a page body.
fn superblock_to_body(sb: &Superblock) -> Vec<u8> {
    let mut body = vec![0u8; PAGE_SIZE - PAGE_HEADER_SIZE];
    let sb_bytes = unsafe {
        std::slice::from_raw_parts(
            sb as *const Superblock as *const u8,
            std::mem::size_of::<Superblock>(),
        )
    };
    body[..sb_bytes.len()].copy_from_slice(sb_bytes);
    body
}
