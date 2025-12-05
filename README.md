# Miurst: Embedded Local Vector Database with HNSW, Chunk Storage, and Metadata

Miurst is a lightweight, fully local, embedded vector database designed for Retrieval-Augmented Generation (RAG) and similar applications.  
It provides:

- A high-performance in‑memory **HNSW** index
- Persistent storage for **chunks**, **metadata**, and **ID mappings**
- Append‑only, corruption‑resistant stores using **MessagePack**
- Optional paged‑file + mmap‑backed indexing (WIP)
- An API suitable for embedding inside Rust, Python (via FFI or bindings), or Java services.

This project is ideal for building **local RAG systems**, agent memory, offline search engines, or lightweight embeddings storage without running an external service.

---

## Features

### Vector Index (HNSW)
- Fully in‑memory hierarchical index
- Fast k‑NN search with adjustable `ef`
- Deterministic inserts
- Configurable `M` and `ef_construction`

### Chunk Store (Text Storage)
- Append‑only file
- Structure: `[u32 length][UTF‑8 bytes]` repeated
- Random-access through offset index
- Stores the *original text* used to generate embeddings

### Metadata Store
- Append‑only file
- MessagePack encoded
- Arbitrary structured metadata via `serde_json::Value`

### ID Map
- Maps HNSW internal node IDs → {chunk_id, meta_id}
- Stored as MessagePack for durability

### EmbeddedDB Wrapper
Unifies:
- HNSW graph
- ChunkStore
- MetaStore
- IDMap

Provides:
- `insert()` – store embedding + text + metadata
- `query()` – search k‑NN and return chunk + metadata
- `save_all()` / `load_all()` – snapshot index + idmap

---

## Architecture Overview

```
┌───────────────────────────────┐
│        EmbeddedDB             │
│ ┌──────────┐  ┌────────────┐  │
│ │ HNSW     │→ │   IDMap    │  │
│ │ Index    │  └────────────┘  │
│ ├──────────┘──────────────────│
│ │ ChunkStore ── stores text   │
│ │ MetaStore  ─ stores JSON    │
│ └─────────────────────────────│
└───────────────────────────────┘
```

---

## Storage Formats

### ChunkStore
```
[offsets[index]] → [u32 length][bytes...]
[offsets[index+1]] → next chunk
...
```

### MetaStore (MessagePack)
```
[u32 length][msgpack bytes]
```

### IdMap (MessagePack)
```
Vec<Option<{chunk_id, meta_id}>>
```

Nothing is overwritten, making corruption extremely unlikely and recovery trivial.

---

## Example Usage

### Insert

```rust
let db = EmbeddedDB::new(16, 64, "chunks.db", "meta.db")?;

let embedding = embed("Rust is a systems language"); // user-side embedding
let chunk = "Rust is a systems language".to_string();
let metadata = json!({"source": "example", "len": chunk.len()});

let id = db.insert(embedding, chunk, metadata).await?;
```

### Query

```rust
let query_embed = embed("Tell me about Rust programming");
let results = db.query(query_embed, 3, 64).await?;

for hit in results {
    println!("Chunk: {}", hit.chunk);
    println!("Score: {}", hit.score);
    println!("Metadata: {}", hit.metadata);
}
```

---

## Snapshotting

```rust
db.save_all("snapshot").await?;
db.load_all("snapshot").await?;
```

This saves:
- `snapshot/index.bin`
- `snapshot/idmap.msgpack`

Chunks and metadata remain in their own files (`chunks.db`, `meta.db`) unless you choose to copy or version them separately.

---

## Performance Benchmarks (Criterion)

Median results on a modern CPU:

| Operation | Time |
|----------|-------|
| Insert (128d vector) | ~29 µs |
| Search k=10, ef=32 | ~63 µs |
| Search k=10, ef=256 | ~63 µs |
| EF sweep | ~34 µs |

HNSW structure is heavily optimized; chunk store and metadata store operate at disk speed but only during insert/read, not during vector search.

---

## When to Use Miurst

Use Miurst if you need:

- A local, embedded vector DB
- Zero external dependencies
- Full on‑disk persistence
- Rust-first safe design
- Lightweight RAG storage engine
- A DB you can ship *inside* your application

Not recommended for:

- Distributed serving
- Massive-scale multi-tenant systems
- Real-time streaming inserts across threads (future work)

---

## Future Improvements

Planned and optional enhancements:

- WAL (write-ahead log) for chunk/meta stores
- mmap‑backed vector slabs (fast startup)
- Delete/GC for old chunks
- Schema for typed metadata
- Bindings: Python / Java / Node
- FFI-safe API
- Optional cosine similarity index type
- Background compaction for append-only files

---

## Project Status

This is a working prototype, suitable for personal RAG systems and offline applications.  
The design is intentionally simple, transparent, and debuggable.

---

## License

MIT.
