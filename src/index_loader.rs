// src/index_loader.rs
//
// Load a paged index.db file back into an in-memory Graph.
//

use anyhow::{Result, bail};

use crate::format::{
    Superblock,
    NodeRecord,
    PAGE_SIZE,
    PAGE_HEADER_SIZE,
    node_records_per_page,
};
use crate::pagestore::PageStoreRO;
use crate::hnsw::{Graph, Node, l2};

/// Load a paged index file, reconstructing a full in-memory Graph.
///
/// This ignores WAL for now (we assume index.db is the latest snapshot).
pub fn load_graph_paged(path: &str) -> Result<Graph> {
    let store = PageStoreRO::open(path)?;

    // Read superblock from page 0
    let body0 = store.page_body(0)?;
    let sb = body_to_superblock(body0)?;
    validate_superblock(&sb)?;

    let node_count = sb.node_count as usize;
    if node_count == 0 {
        let mut g = Graph::new(sb.m as usize, sb.ef_construction as usize, l2);
        g.max_level = sb.max_level;
        g.enter_point = if sb.enter_point < 0 {
            None
        } else {
            Some(sb.enter_point as usize)
        };
        return Ok(g);
    }

    let dims = sb.dims as usize;
    let per_page = node_records_per_page();
    let node_rec_size = std::mem::size_of::<NodeRecord>();

    // Read node records
    let mut node_records: Vec<NodeRecord> = Vec::with_capacity(node_count);
    for page_i in 0..sb.node_table_pages {
        let pid = sb.node_table_start + page_i;
        let body = store.page_body(pid)?;
        let records_in_page = per_page.min(node_count - node_records.len());
        for i in 0..records_in_page {
            let off = i * node_rec_size;
            let rec = unsafe {
                *(body[off..off + node_rec_size].as_ptr() as *const NodeRecord)
            };
            node_records.push(rec);
        }
    }

    if node_records.len() != node_count {
        bail!(
            "Expected {} node records, got {}",
            node_count,
            node_records.len()
        );
    }

    //
    // Reconstruct vectors and adjacency from slabs.
    //
    // We read full slabs into RAM for now.
    //

    // Vector slab
    let vec_body_size = PAGE_SIZE - PAGE_HEADER_SIZE;
    let vec_total_bytes = (node_count * dims * std::mem::size_of::<f32>()) as usize;
    let mut vec_slab = vec![0u8; vec_total_bytes];
    let mut written = 0usize;
    for page_i in 0..sb.vec_slab_pages {
        let pid = sb.vec_slab_start + page_i;
        let body = store.page_body(pid)?;
        let len = (vec_total_bytes - written).min(body.len());
        vec_slab[written..written + len].copy_from_slice(&body[..len]);
        written += len;
        if written >= vec_total_bytes {
            break;
        }
    }

    // Adjacency slab
    let adj_body_size = PAGE_SIZE - PAGE_HEADER_SIZE;
    let mut adj_slab: Vec<u8> = Vec::new();

    // total adj bytes = max(adj_offset + adj_len*4)
    let mut max_adj_end: u64 = 0;
    for rec in &node_records {
        let end = rec.adj_offset + rec.adj_len as u64 * std::mem::size_of::<u32>() as u64;
        if end > max_adj_end {
            max_adj_end = end;
        }
    }
    let adj_total_bytes = max_adj_end as usize;
    adj_slab.resize(adj_total_bytes, 0u8);
    let mut written_adj = 0usize;
    for page_i in 0..sb.adj_slab_pages {
        let pid = sb.adj_slab_start + page_i;
        let body = store.page_body(pid)?;
        let len = (adj_total_bytes - written_adj).min(body.len());
        adj_slab[written_adj..written_adj + len].copy_from_slice(&body[..len]);
        written_adj += len;
        if written_adj >= adj_total_bytes {
            break;
        }
    }

    // Build Graph
    let mut g = Graph::new(sb.m as usize, sb.ef_construction as usize, l2);
    g.max_level = sb.max_level;
    g.enter_point = if sb.enter_point < 0 {
        None
    } else {
        Some(sb.enter_point as usize)
    };

    // Fill nodes
    g.nodes.reserve(node_count);

    for (id, rec) in node_records.into_iter().enumerate() {
        // vector
        let vec_off = rec.vec_offset as usize;
        let vec_bytes = &vec_slab[vec_off..vec_off + dims * std::mem::size_of::<f32>()];
        let floats: Vec<f32> = unsafe {
            let ptr = vec_bytes.as_ptr() as *const f32;
            std::slice::from_raw_parts(ptr, dims).to_vec()
        };

        // adjacency
        let mut adj_list: Vec<Vec<u32>> = Vec::new();
        let mut remaining = rec.adj_len as usize;
        let mut pos = rec.adj_offset as usize;

        while remaining > 0 {
            // first a count
            if remaining == 0 {
                break;
            }
            let cnt_bytes = &adj_slab[pos..pos + std::mem::size_of::<u32>()];
            let cnt = unsafe {
                *(cnt_bytes.as_ptr() as *const u32)
            } as usize;
            pos += std::mem::size_of::<u32>();
            remaining -= 1;

            if cnt == 0 {
                adj_list.push(Vec::new());
                continue;
            }

            let mut neighbors = Vec::with_capacity(cnt);
            for _ in 0..cnt {
                let nbytes = &adj_slab[pos..pos + std::mem::size_of::<u32>()];
                let nid = unsafe {
                    *(nbytes.as_ptr() as *const u32)
                };
                neighbors.push(nid);
                pos += std::mem::size_of::<u32>();
                remaining -= 1;
            }
            adj_list.push(neighbors);
        }

        g.nodes.push(Node {
            embedding: floats,
            adj_list,
        });
    }

    Ok(g)
}

fn body_to_superblock(body: &[u8]) -> Result<Superblock> {
    if body.len() < std::mem::size_of::<Superblock>() {
        bail!("Superblock page body too small");
    }
    let sb = unsafe {
        *(body.as_ptr() as *const Superblock)
    };
    Ok(sb)
}

fn validate_superblock(sb: &Superblock) -> Result<()> {
    if &sb.magic != crate::format::MAGIC_INDEX {
        bail!("Invalid index magic");
    }
    if sb.page_size as usize != crate::format::PAGE_SIZE {
        bail!("Page size mismatch in index");
    }
    Ok(())
}
