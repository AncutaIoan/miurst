use std::io::Seek;
use anyhow::Result;
use miurst::pagestore::PageStore;
use miurst::format::{Superblock, PAGE_SIZE, PAGE_HEADER_SIZE, MAGIC_INDEX, page_offset, PageHeader};

#[test]
fn test_superblock_roundtrip() -> Result<()> {
    let path = "test_superblock.db";

    // Create with a very small page count for testing
    let mut store = PageStore::create(path, 4)?;

    // Create a sample superblock
    let sb = Superblock {
        magic: *MAGIC_INDEX,
        version: 1,
        page_size: PAGE_SIZE as u32,
        dims: 128,
        m: 16,
        ef_construction: 64,
        max_level: 3,
        enter_point: 1,
        node_count: 42,

        node_table_start: 1,
        node_table_pages: 1,
        vec_slab_start: 2,
        vec_slab_pages: 1,
        adj_slab_start: 3,
        adj_slab_pages: 1,

        distance_type: 0,
        reserved: [0; 64],
    };

    // Write + flush
    store.write_superblock(&sb)?;
    store.flush()?;

    // Re-open file
    let store2 = PageStore::open(path)?;
    let loaded = store2.load_superblock()?;

    assert_eq!(loaded.magic, sb.magic);
    assert_eq!(loaded.version, sb.version);
    assert_eq!(loaded.page_size, sb.page_size);
    assert_eq!(loaded.dims, sb.dims);
    assert_eq!(loaded.m, sb.m);
    assert_eq!(loaded.ef_construction, sb.ef_construction);
    assert_eq!(loaded.max_level, sb.max_level);
    assert_eq!(loaded.enter_point, sb.enter_point);
    assert_eq!(loaded.node_count, sb.node_count);

    assert_eq!(loaded.node_table_start, sb.node_table_start);
    assert_eq!(loaded.vec_slab_start, sb.vec_slab_start);
    assert_eq!(loaded.adj_slab_start, sb.adj_slab_start);

    Ok(())
}

#[test]
fn test_page_write_read_checksum() -> Result<()> {
    let path = "test_page_rw.db";
    let mut store = PageStore::create(path, 4)?;

    let body = b"Hello world!";
    store.write_page_body(1, body)?;
    store.flush()?;

    let read_back = store.read_page_body(1)?;

    assert_eq!(&read_back[..body.len()], body);
    assert!(read_back.len() == PAGE_SIZE - PAGE_HEADER_SIZE);

    Ok(())
}

#[test]
fn test_page_header_correct() -> Result<()> {
    let path = "test_page_headers.db";
    let store = PageStore::create(path, 4)?;

    // Iterate through all pages (0..num_pages)
    for pid in 0..store.num_pages() {
        let off = page_offset(pid);

        // FIX: mmap() returns Result<&MmapMut>
        let mmap = store.mmap()?;
        let page = &mmap[off..off + PAGE_SIZE];

        // Read header struct
        let header = unsafe {
            *(page.as_ptr() as *const PageHeader)
        };

        assert_eq!(header.page_id, pid);
    }

    Ok(())
}



#[test]
fn test_checksum_validation() -> Result<()> {
    let path = "test_checksum.db";
    let mut store = PageStore::create(path, 4)?;

    store.write_page_body(1, b"AAA")?;
    store.flush()?;

    // Corrupt checksum manually in the file
    {
        use std::fs::OpenOptions;
        use std::io::Write;

        let mut f = OpenOptions::new().write(true).open(path)?;
        // Corrupt 4 bytes inside the body
        f.seek(std::io::SeekFrom::Start((PAGE_SIZE + 20) as u64))?;
        f.write_all(&[0xFF, 0xAB, 0xDE, 0x55])?;
    }

    // Now checksum should fail
    let bad = store.read_page_body(1);
    assert!(bad.is_err(), "checksum mismatch should error");

    Ok(())
}
