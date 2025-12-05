// src/index_paged.rs
//
// Read-only mmap-backed view of a paged HNSW index.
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
use crate::hnsw::l2;

/// Read-only paged index.
pub struct PagedIndex {
    store: PageStoreRO,
    superblock: Superblock,
    node_rec_size: usize,
    per_page: usize,
}

impl PagedIndex {
    pub fn open(path: &str) -> Result<Self> {
        let store = PageStoreRO::open(path)?;
        let body0 = store.page_body(0)?;
        let sb = body_to_superblock(body0)?;
        validate_superblock(&sb)?;

        Ok(Self {
            store,
            superblock: sb,
            node_rec_size: std::mem::size_of::<NodeRecord>(),
            per_page: node_records_per_page(),
        })
    }

    pub fn dims(&self) -> usize {
        self.superblock.dims as usize
    }

    pub fn node_count(&self) -> usize {
        self.superblock.node_count as usize
    }

    /// Get the NodeRecord for a given node id.
    pub fn node_record(&self, id: usize) -> Result<NodeRecord> {
        if id >= self.node_count() {
            bail!("node_record: id {} out of range", id);
        }
        let page_index = id / self.per_page;
        let in_page = id % self.per_page;

        let pid = self.superblock.node_table_start + page_index as u32;
        let body = self.store.page_body(pid)?;
        let off = in_page * self.node_rec_size;
        let rec = unsafe {
            *(body[off..off + self.node_rec_size].as_ptr() as *const NodeRecord)
        };
        Ok(rec)
    }

    /// Get embedding vector for a node as Vec<f32> (copy for now).
    pub fn embedding(&self, id: usize) -> Result<Vec<f32>> {
        let rec = self.node_record(id)?;
        let dims = self.dims();
        let total_bytes = dims * std::mem::size_of::<f32>();

        let mut remaining = total_bytes;
        let mut buf = Vec::with_capacity(total_bytes);
        buf.resize(total_bytes, 0u8);

        // location in slab (relative to vec_slab_start body)
        let mut slab_off = rec.vec_offset as usize;

        for page_i in 0..self.superblock.vec_slab_pages {
            let pid = self.superblock.vec_slab_start + page_i;
            let body = self.store.page_body(pid)?;

            if slab_off >= body.len() {
                slab_off -= body.len();
                continue;
            }

            let chunk = &body[slab_off..];
            let len = remaining.min(chunk.len());
            let dest_off = total_bytes - remaining;
            buf[dest_off..dest_off + len].copy_from_slice(&chunk[..len]);
            remaining -= len;
            slab_off = 0;

            if remaining == 0 {
                break;
            }
        }

        if remaining != 0 {
            bail!("embedding: incomplete slab read");
        }

        let floats: Vec<f32> = unsafe {
            let ptr = buf.as_ptr() as *const f32;
            std::slice::from_raw_parts(ptr, dims).to_vec()
        };

        Ok(floats)
    }

    /// Return adjacency lists as Vec<Vec<u32>> for a node.
    pub fn adjacency(&self, id: usize) -> Result<Vec<Vec<u32>>> {
        let rec = self.node_record(id)?;

        let total_u32 = rec.adj_len as usize;
        if total_u32 == 0 {
            return Ok(Vec::new());
        }

        let total_bytes = total_u32 * std::mem::size_of::<u32>();
        let mut buf = Vec::with_capacity(total_bytes);
        buf.resize(total_bytes, 0u8);

        let mut remaining = total_bytes;
        let mut slab_off = rec.adj_offset as usize;

        for page_i in 0..self.superblock.adj_slab_pages {
            let pid = self.superblock.adj_slab_start + page_i;
            let body = self.store.page_body(pid)?;

            if slab_off >= body.len() {
                slab_off -= body.len();
                continue;
            }

            let chunk = &body[slab_off..];
            let len = remaining.min(chunk.len());
            let dest_off = total_bytes - remaining;
            buf[dest_off..dest_off + len].copy_from_slice(&chunk[..len]);
            remaining -= len;
            slab_off = 0;

            if remaining == 0 {
                break;
            }
        }

        if remaining != 0 {
            bail!("adjacency: incomplete slab read");
        }

        // Decode flattened [cnt, n0, n1, ..., cnt, ...]
        let mut res: Vec<Vec<u32>> = Vec::new();
        let mut pos = 0usize;
        let mut remaining_u32 = total_u32;

        while remaining_u32 > 0 {
            let cnt_bytes =
                &buf[pos..pos + std::mem::size_of::<u32>()];
            let cnt = unsafe { *(cnt_bytes.as_ptr() as *const u32) } as usize;
            pos += std::mem::size_of::<u32>();
            remaining_u32 -= 1;

            let mut level_neighbors = Vec::with_capacity(cnt);
            for _ in 0..cnt {
                let nbytes =
                    &buf[pos..pos + std::mem::size_of::<u32>()];
                let nid = unsafe { *(nbytes.as_ptr() as *const u32) };
                level_neighbors.push(nid);
                pos += std::mem::size_of::<u32>();
                remaining_u32 -= 1;
            }
            res.push(level_neighbors);
        }

        Ok(res)
    }

    /// Simple distance helper using L2 on copied embeddings.
    pub fn distance_l2(&self, a: usize, b: usize) -> Result<f32> {
        let va = self.embedding(a)?;
        let vb = self.embedding(b)?;
        Ok(l2(&va, &vb))
    }
}

fn body_to_superblock(body: &[u8]) -> Result<Superblock> {
    if body.len() < std::mem::size_of::<Superblock>() {
        bail!("Superblock body too small");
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
        bail!("Page size mismatch");
    }
    Ok(())
}
