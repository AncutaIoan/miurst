// src/format.rs
//
// Low-level on-disk layout definitions for the Miurst index.
//
// This is intentionally small and has no I/O logic.
//

use std::mem;

/// Size of a physical page in bytes (must match OS page size for mmap efficiency).
pub const PAGE_SIZE: usize = 4096;

/// Magic bytes for the index file.
pub const MAGIC_INDEX: &[u8; 8] = b"MIURSTDB";

/// Current index file format version.
pub const INDEX_VERSION: u32 = 1;

/// Size in bytes of the per-page header (checksum + page_id).
pub const PAGE_HEADER_SIZE: usize = mem::size_of::<PageHeader>();

/// Header stored at the beginning of *every* page.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct PageHeader {
    /// CRC32 of the page body (bytes after this header).
    pub checksum: u32,
    /// Logical page id. Must match physical page index.
    pub page_id: u32,
}

/// Superblock stored in page 0 (after the PageHeader).
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct Superblock {
    pub magic: [u8; 8],        // "MIURSTDB"
    pub version: u32,          // format version
    pub page_size: u32,        // 4096 for now
    pub dims: u32,             // embedding dimension (all vectors)
    pub m: u32,                // HNSW M
    pub ef_construction: u32,  // HNSW ef_construction
    pub max_level: i32,        // current max level in graph
    pub enter_point: i32,      // entry node id or -1
    pub node_count: u32,       // number of nodes

    // Page ranges (in logical page ids)
    pub node_table_start: u32, // first page of node table
    pub node_table_pages: u32, // how many pages
    pub vec_slab_start: u32,   // first page of vector slab
    pub vec_slab_pages: u32,
    pub adj_slab_start: u32,   // first page of adjacency slab
    pub adj_slab_pages: u32,

    pub distance_type: u32,    // 0 = L2, (future: 1 = Cosine, ...)
    pub reserved: [u8; 64],    // padding / future use
}

/// Per-node record in the node table.
///
/// This is fixed-size so we can pack many NodeRecords per page.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct NodeRecord {
    /// Byte offset of this node's embedding within the vector slab
    /// (relative to the start of vec slab body region).
    pub vec_offset: u64,

    /// Byte offset of this node's adjacency data within the adjacency slab
    /// (relative to the start of adj slab body region).
    pub adj_offset: u64,

    /// Number of u32 entries stored for this node's adjacency encoding
    /// (including count headers and neighbor ids).
    pub adj_len: u32,

    /// Highest level this node participates in (0-based).
    pub level: u8,

    /// Padding (unused, but keeps NodeRecord 8-byte aligned).
    pub _pad: [u8; 3],
}

impl Superblock {
    pub fn new_empty() -> Self {
        Self {
            magic: *MAGIC_INDEX,
            version: INDEX_VERSION,
            page_size: PAGE_SIZE as u32,
            dims: 0,
            m: 0,
            ef_construction: 0,
            max_level: -1,
            enter_point: -1,
            node_count: 0,
            node_table_start: 0,
            node_table_pages: 0,
            vec_slab_start: 0,
            vec_slab_pages: 0,
            adj_slab_start: 0,
            adj_slab_pages: 0,
            distance_type: 0,
            reserved: [0u8; 64],
        }
    }
}

/// How many NodeRecords fit in one page body.
pub fn node_records_per_page() -> usize {
    let body = PAGE_SIZE - PAGE_HEADER_SIZE;
    body / mem::size_of::<NodeRecord>()
}

/// Total pages needed for given node count.
pub fn node_table_pages_for_nodes(node_count: usize) -> usize {
    let per_page = node_records_per_page().max(1);
    (node_count + per_page - 1) / per_page
}

/// File offset (in bytes) of a given page.
#[inline]
pub fn page_offset(page_id: u32) -> usize {
    (page_id as usize) * PAGE_SIZE
}
