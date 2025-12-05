// src/pagestore.rs
//
// PageStore: mmap-backed paged file with per-page header + checksum.
//

use crate::format::{
    PAGE_SIZE, PageHeader, PAGE_HEADER_SIZE, page_offset,
    Superblock, MAGIC_INDEX
};

use anyhow::{Result, bail};
use crc32fast::Hasher as Crc32;
use memmap2::{MmapMut, Mmap, MmapOptions};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::{mem, ptr};

/// Read/write page store (mutable).
pub struct PageStore {
    file: File,
    mmap: MmapMut,
    num_pages: u32,
}

impl PageStore {
    // ---------------------------------------------------------------------
    //  Accessors (FIXED)
    // ---------------------------------------------------------------------

    /// Mutable access to the underlying mmap buffer.
    pub fn mmap_mut(&mut self) -> Result<&mut MmapMut> {
        Ok(&mut self.mmap)
    }

    /// Read-only access to the underlying mmap buffer.
    pub fn mmap(&self) -> Result<&MmapMut> {
        Ok(&self.mmap)
    }

    // ---------------------------------------------------------------------
    //  Constructors
    // ---------------------------------------------------------------------

    /// Create a brand-new paged file with a fixed number of pages.
    pub fn create(path: &str, num_pages: u32) -> Result<Self> {
        let file_exists = Path::new(path).exists();

        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)?;

        let len = num_pages as u64 * PAGE_SIZE as u64;
        file.set_len(len)?;

        let mut mmap = unsafe { MmapOptions::new().map_mut(&file)? };

        // Initialize all page headers + zeroed bodies
        for pid in 0..num_pages {
            let off = page_offset(pid);

            let header = PageHeader {
                checksum: 0,
                page_id: pid,
            };

            let header_bytes = unsafe {
                std::slice::from_raw_parts(
                    &header as *const PageHeader as *const u8,
                    PAGE_HEADER_SIZE,
                )
            };

            let page = &mut mmap[off..off + PAGE_SIZE];
            page[..PAGE_HEADER_SIZE].copy_from_slice(header_bytes);
            for b in &mut page[PAGE_HEADER_SIZE..] {
                *b = 0;
            }
        }

        if !file_exists {
            file.sync_all()?;
        }

        Ok(Self { file, mmap, num_pages })
    }

    /// Open an existing file for mutable operations.
    pub fn open(path: &str) -> Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)?;

        let metadata = file.metadata()?;
        let len = metadata.len() as usize;

        if len % PAGE_SIZE != 0 {
            bail!("Invalid paged file size (not divisible by PAGE_SIZE)");
        }

        let num_pages = (len / PAGE_SIZE) as u32;
        let mmap = unsafe { MmapMut::map_mut(&file)? };

        Ok(Self { file, mmap, num_pages })
    }

    pub fn num_pages(&self) -> u32 {
        self.num_pages
    }

    // ---------------------------------------------------------------------
    //  Page Body Access
    // ---------------------------------------------------------------------

    /// Returns mutable access to the page *body* (after PageHeader).
    pub fn page_body_mut(&mut self, page_id: u32) -> Result<&mut [u8]> {
        if page_id >= self.num_pages {
            bail!("page_body_mut: page {} out of range", page_id);
        }

        let off = page_offset(page_id);
        let page = &mut self.mmap[off..off + PAGE_SIZE];
        Ok(&mut page[PAGE_HEADER_SIZE..])
    }

    /// Returns a *copy* of the page body (verifies checksum).
    pub fn read_page_body(&self, page_id: u32) -> Result<Vec<u8>> {
        if page_id >= self.num_pages {
            bail!("read_page_body: page {} out of range", page_id);
        }

        let off = page_offset(page_id);
        let page = &self.mmap[off..off + PAGE_SIZE];

        let header = unsafe { *(page.as_ptr() as *const PageHeader) };

        if header.page_id != page_id {
            bail!(
                "Page id mismatch: header {}, expected {}",
                header.page_id, page_id
            );
        }

        let body = &page[PAGE_HEADER_SIZE..];

        let mut hasher = Crc32::new();
        hasher.update(body);
        let crc = hasher.finalize();

        if crc != header.checksum {
            bail!(
                "Checksum mismatch on page {}: stored={}, computed={}",
                page_id,
                header.checksum,
                crc
            );
        }

        Ok(body.to_vec())
    }

    /// Write a body to a page (zero-padded), compute checksum.
    pub fn write_page_body(&mut self, page_id: u32, body: &[u8]) -> Result<()> {
        if page_id >= self.num_pages {
            bail!("write_page_body: page {} out of range", page_id);
        }

        let off = page_offset(page_id);
        let page = &mut self.mmap[off..off + PAGE_SIZE];

        // Prepare a zero-padded buffer for checksum
        let mut buf = vec![0u8; PAGE_SIZE - PAGE_HEADER_SIZE];
        let n = body.len().min(buf.len());
        buf[..n].copy_from_slice(&body[..n]);

        let mut hasher = Crc32::new();
        hasher.update(&buf);
        let checksum = hasher.finalize();

        let header = PageHeader {
            checksum,
            page_id,
        };

        let header_bytes = unsafe {
            std::slice::from_raw_parts(
                &header as *const PageHeader as *const u8,
                PAGE_HEADER_SIZE,
            )
        };

        page[..PAGE_HEADER_SIZE].copy_from_slice(header_bytes);
        page[PAGE_HEADER_SIZE..].copy_from_slice(&buf);

        Ok(())
    }

    /// Flush dirty pages to disk.
    pub fn flush(&self) -> Result<()> {
        self.mmap.flush()?;
        self.file.sync_all()?;
        Ok(())
    }

    // ---------------------------------------------------------------------
    //  SUPERBLOCK (page 0)
    // ---------------------------------------------------------------------

    /// Store the Superblock into page 0.
    pub fn write_superblock(&mut self, sb: &Superblock) -> Result<()> {
        let mmap = self.mmap_mut()?;

        let off = page_offset(0);
        let page = &mut mmap[off..off + PAGE_SIZE];

        // Page header (checksum = 0 for now)
        let header = PageHeader {
            checksum: 0,
            page_id: 0,
        };

        let header_bytes = unsafe {
            std::slice::from_raw_parts(
                &header as *const PageHeader as *const u8,
                PAGE_HEADER_SIZE,
            )
        };

        page[..PAGE_HEADER_SIZE].copy_from_slice(header_bytes);

        // Superblock payload
        let sb_bytes = unsafe {
            std::slice::from_raw_parts(
                sb as *const Superblock as *const u8,
                mem::size_of::<Superblock>(),
            )
        };

        page[PAGE_HEADER_SIZE..PAGE_HEADER_SIZE + sb_bytes.len()]
            .copy_from_slice(sb_bytes);

        // Zero remainder of page body
        for b in &mut page[PAGE_HEADER_SIZE + sb_bytes.len()..] {
            *b = 0;
        }

        Ok(())
    }

    /// Load the Superblock from page 0.
    pub fn load_superblock(&self) -> Result<Superblock> {
        let mmap = self.mmap()?;

        let off = page_offset(0);
        let page = &mmap[off..off + PAGE_SIZE];

        let sb_ptr = &page[PAGE_HEADER_SIZE] as *const u8;
        let sb: Superblock = unsafe { ptr::read(sb_ptr as *const Superblock) };

        if sb.magic != *MAGIC_INDEX {
            bail!("Invalid magic in superblock");
        }

        Ok(sb)
    }
}


// ========================================================================
// Read-only view
// ========================================================================

pub struct PageStoreRO {
    mmap: Mmap,
    num_pages: u32,
}

impl PageStoreRO {
    pub fn open(path: &str) -> Result<Self> {
        let file = File::open(path)?;
        let metadata = file.metadata()?;
        let len = metadata.len() as usize;

        if len % PAGE_SIZE != 0 {
            bail!("Invalid paged file length (not multiple of PAGE_SIZE)");
        }

        let num_pages = (len / PAGE_SIZE) as u32;
        let mmap = unsafe { Mmap::map(&file)? };

        let ro = Self { mmap, num_pages };

        // ---------- FAST: verify all pages once ----------
        for pid in 0..ro.num_pages {
            ro.verify_page(pid)?;
        }

        Ok(ro)
    }

    fn verify_page(&self, page_id: u32) -> Result<()> {
        let off = page_offset(page_id);
        let page = &self.mmap[off..off + PAGE_SIZE];

        let header = unsafe { *(page.as_ptr() as *const PageHeader) };
        if header.page_id != page_id {
            bail!(
                "Page id mismatch: header {}, expected {}",
                header.page_id, page_id
            );
        }

        let body = &page[PAGE_HEADER_SIZE..];

        let mut hasher = Crc32::new();
        hasher.update(body);
        let crc = hasher.finalize();

        if crc != header.checksum {
            bail!(
                "Checksum mismatch on page {}: stored {}, computed {}",
                page_id,
                header.checksum,
                crc
            );
        }

        Ok(())
    }

    pub fn page_body(&self, page_id: u32) -> Result<&[u8]> {
        if page_id >= self.num_pages {
            bail!("page_body: {} out of range", page_id);
        }

        let off = page_offset(page_id);
        let page = &self.mmap[off..off + PAGE_SIZE];
        Ok(&page[PAGE_HEADER_SIZE..])
    }

    /// Read a page body into a Vec<u8>, verifying checksum.
    pub fn read_page_body(&self, page_id: u32) -> Result<Vec<u8>> {
        if page_id >= self.num_pages {
            bail!("read_page_body: page {} out of range", page_id);
        }

        let off = page_offset(page_id);
        let page = &self.mmap[off..off + PAGE_SIZE];

        // Decode header
        let header: PageHeader = unsafe {
            *(page.as_ptr() as *const PageHeader)
        };

        if header.page_id != page_id {
            bail!(
                "Page id mismatch: header {}, expected {}",
                header.page_id,
                page_id
            );
        }

        let body = &page[PAGE_HEADER_SIZE..];

        // Compute checksum
        let mut hasher = Crc32::new();
        hasher.update(body);
        let crc = hasher.finalize();

        if crc != header.checksum {
            bail!(
                "Checksum mismatch on page {}: stored {}, computed {}",
                page_id,
                header.checksum,
                crc
            );
        }

        Ok(body.to_vec())
    }

}
