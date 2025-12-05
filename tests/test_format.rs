use miurst::format::*;
use anyhow::Result;
use std::mem;


#[test]
fn test_superblock_defaults() -> Result<()> {
    let sb = Superblock::new_empty();

    assert_eq!(sb.magic, *MAGIC_INDEX);
    assert_eq!(sb.version, INDEX_VERSION);
    assert_eq!(sb.page_size, PAGE_SIZE as u32);

    // unused fields must be zero
    assert_eq!(sb.node_count, 0);
    assert_eq!(sb.distance_type, 0);

    // reserved bytes must be all zero
    assert!(sb.reserved.iter().all(|&b| b == 0));

    Ok(())
}

#[test]
fn test_superblock_struct_size() -> Result<()> {
    // Any change here breaks on-disk layout!
    let rust_size = mem::size_of::<Superblock>();

    let expected =
        8 +
            4 +
            4 +
            4 +
            4 +
            4 +
            4 +
            4 +
            4 +
            4 + 4 +
            4 + 4 +
            4 + 4 +
            4 +
            64;

    assert_eq!(
        rust_size,
        expected,
        "Superblock size changed! This breaks binary compatibility."
    );

    Ok(())
}


#[test]
fn test_node_record_struct_size() -> Result<()> {
    let rust_size = mem::size_of::<NodeRecord>();

    // expected:
    // u64 vec_offset
    // u64 adj_offset
    // u32 adj_len
    // u8 level
    // [u8;3] pad
    let expected = 8 + 8 + 4 + 1 + 3;

    assert_eq!(
        rust_size,
        expected,
        "NodeRecord struct size changed — breaks on-disk layout."
    );

    Ok(())
}


#[test]
fn test_page_offset_math() -> Result<()> {
    assert_eq!(page_offset(0), 0);
    assert_eq!(page_offset(1), PAGE_SIZE);
    assert_eq!(page_offset(2), PAGE_SIZE * 2);
    assert_eq!(page_offset(10), PAGE_SIZE * 10);

    Ok(())
}

#[test]
fn test_node_records_per_page() -> Result<()> {
    let per_page = node_records_per_page();
    let record_size = mem::size_of::<NodeRecord>();
    let body = PAGE_SIZE - PAGE_HEADER_SIZE;

    assert_eq!(
        per_page,
        body / record_size,
        "node_records_per_page() calculation incorrect"
    );

    // Must fit at least one
    assert!(per_page >= 1);

    Ok(())
}

#[test]
fn test_node_table_pages_for_nodes() -> Result<()> {
    let per = node_records_per_page();

    assert_eq!(node_table_pages_for_nodes(0), 0);
    assert_eq!(node_table_pages_for_nodes(1), 1);
    assert_eq!(node_table_pages_for_nodes(per), 1);
    assert_eq!(node_table_pages_for_nodes(per + 1), 2);

    Ok(())
}

#[test]
fn test_magic_index_bytes() -> Result<()> {
    assert_eq!(MAGIC_INDEX, b"MIURSTDB");
    assert_eq!(MAGIC_INDEX.len(), 8);

    Ok(())
}
