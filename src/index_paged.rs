use anyhow::{bail, Result};

use crate::format::{
    node_records_per_page,
    NodeRecord,
    Superblock,
};
use crate::hnsw::l2;
use crate::pagestore::PageStoreRO;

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
            node_rec_size: size_of::<NodeRecord>(),
            per_page: node_records_per_page(),
        })
    }

    #[inline]
    pub fn dims(&self) -> usize {
        self.superblock.dims as usize
    }

    #[inline]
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
        let body = self.store.page_body(pid)?; // &[u8]

        let off = in_page * self.node_rec_size;

        if off + self.node_rec_size > body.len() {
            bail!("node_record: out-of-bounds read in page");
        }

        // SAFETY:
        // - `off + size_of::<NodeRecord>()` is checked above
        // - alignment is not guaranteed → use read_unaligned
        let rec = unsafe {
            let ptr = body.as_ptr().add(off) as *const NodeRecord;
            std::ptr::read_unaligned(ptr)
        };

        Ok(rec)
    }

    /// Get embedding vector for a node as Vec<f32> (copy into final buffer only).
    pub fn embedding(&self, id: usize) -> Result<Vec<f32>> {
        let rec = self.node_record(id)?;
        let dims = self.dims();

        // Total bytes of the embedding
        let total_bytes = dims * size_of::<f32>();

        // Allocate Vec<f32> directly — final buffer.
        let mut vec: Vec<std::mem::MaybeUninit<f32>> = Vec::with_capacity(dims);
        unsafe { vec.set_len(dims); }

        let mut remaining = total_bytes;
        let mut slab_off = rec.vec_offset as usize;

        // Destination pointer as raw u8*
        let mut dest_ptr = vec.as_mut_ptr() as *mut u8;

        for page_i in 0..self.superblock.vec_slab_pages {
            if remaining == 0 {
                break;
            }

            let pid = self.superblock.vec_slab_start + page_i;
            let body = self.store.page_body(pid)?; // &[u8]

            // Skip whole pages until we get into the right offset
            if slab_off >= body.len() {
                slab_off -= body.len();
                continue;
            }

            let chunk = &body[slab_off..];
            let len = remaining.min(chunk.len());

            // SAFETY:
            // - dest_ptr is within vec's allocated memory
            // - len bytes are valid from `chunk`
            unsafe {
                std::ptr::copy_nonoverlapping(chunk.as_ptr(), dest_ptr, len);
                dest_ptr = dest_ptr.add(len);
            }

            remaining -= len;
            slab_off = 0;
        }

        if remaining != 0 {
            bail!("embedding: incomplete slab read");
        }

        Ok(unsafe { vec.into_iter().map(|x| x.assume_init()).collect() })
    }

    /// Return adjacency lists as Vec<Vec<u32>> for a node.
    /// Slab is encoded as flattened [cnt, n0, n1, ..., cnt, ...].
    pub fn adjacency(&self, id: usize) -> Result<Vec<Vec<u32>>> {
        let rec = self.node_record(id)?;

        let total_u32 = rec.adj_len as usize;
        if total_u32 == 0 {
            return Ok(Vec::new());
        }

        let total_bytes = total_u32 * size_of::<u32>();

        // Allocate final buffer as u32s (no intermediate Vec<u8>).
        let mut data: Vec<std::mem::MaybeUninit<u32>> = Vec::with_capacity(total_u32);
        unsafe {
            data.set_len(total_u32);
        }

        let mut remaining = total_bytes;
        let mut slab_off = rec.adj_offset as usize;

        // Raw pointer to u32 buffer as bytes
        let mut dest_ptr = data.as_mut_ptr() as *mut u8;

        for page_i in 0..self.superblock.adj_slab_pages {
            if remaining == 0 {
                break;
            }

            let pid = self.superblock.adj_slab_start + page_i;
            let body = self.store.page_body(pid)?; // &[u8]

            if slab_off >= body.len() {
                slab_off -= body.len();
                continue;
            }

            let chunk = &body[slab_off..];
            let len = remaining.min(chunk.len());

            // SAFETY:
            // - dest_ptr points into `data`'s backing storage
            // - len bytes from chunk are valid
            unsafe {
                std::ptr::copy_nonoverlapping(chunk.as_ptr(), dest_ptr, len);
                dest_ptr = dest_ptr.add(len);
            }

            remaining -= len;
            slab_off = 0;
        }

        if remaining != 0 {
            bail!("adjacency: incomplete slab read");
        }

        // Now `data` is the full sequence of u32s: [cnt, n0, n1, ..., cnt, ...]
        let data: Vec<u32> = unsafe { data.into_iter().map(|x| x.assume_init()).collect() };
        let mut res: Vec<Vec<u32>> = Vec::new();
        let mut pos = 0usize;

        while pos < total_u32 {
            let cnt = data[pos] as usize;
            pos += 1;

            if pos + cnt > total_u32 {
                bail!("adjacency: malformed slab (cnt out of bounds)");
            }

            // Slice for this level’s neighbors
            let level_slice = &data[pos..pos + cnt];
            pos += cnt;

            // If you ever want zero-allocation adjacency,
            // you could change the API to return slices instead of Vec<Vec<u32>>.
            res.push(level_slice.to_vec());
        }

        Ok(res)
    }

    /// Simple distance helper using L2 on copied embeddings.
    /// Mostly for debugging or one-off calls — avoid in hot loops.
    pub fn distance_l2(&self, a: usize, b: usize) -> Result<f32> {
        let va = self.embedding(a)?;
        let vb = self.embedding(b)?;
        Ok(l2(&va, &vb))
    }
}

fn body_to_superblock(body: &[u8]) -> Result<Superblock> {
    if body.len() < size_of::<Superblock>() {
        bail!("Superblock body too small");
    }

    // SAFETY:
    // - size checked above
    // - Superblock is #[repr(C)] (assumed from your format module)
    let sb = unsafe { *(body.as_ptr() as *const Superblock) };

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
