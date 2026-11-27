# shard-shoggoth

A small sharded checkpoint format and toolkit in Rust with CRC32C checksums, generation-
scoped shard files, atomic index replacement, and memory-mapped reads.

## Why this exists

Checkpoint formats are usually tied to a training framework. This project isolates the
storage mechanics:

- a binary index with tensor metadata;
- 64-byte aligned shard payloads;
- CRC32C per tensor;
- generation-scoped shard names so an old index never points at overwritten data;
- index rename after shard fsync;
- mmap-backed raw tensor access and typed extraction.

## Design overview

```text
TensorSpec[] -> shard planner -> .shard<generation>_N files
                                   |
                                   v
                         CRC32C per tensor
                                   |
                                   v
                  .index (written to temp, fsynced, renamed last)
                                   |
                                   v
                Checkpoint::open -> mmap shards -> raw/tensor/verify
```

- Shards are raw little-endian `f32` payloads with alignment padding between tensors.
- The index records name, shape, shard, offset, byte length, and CRC32C.
- Every write uses a new generation number in the shard file names. The index is renamed
  into place only after all shards are synced, so a crash before the index rename leaves
  the previous checkpoint valid.
- Old generation shards are intentionally not deleted automatically; cleanup is a future
  operation.
- `raw` returns a zero-copy byte slice from the mmap. `tensor` copies into a `Vec<f32>`.
- `verify` recomputes every tensor checksum.

### Safety

The reader maps shard files read-only with `memmap2`. The one unsafe call is documented at
its call site: callers must not truncate or modify shard files while a `Checkpoint` is
alive. The writer uses temp files, `sync_all`, and rename.

## Build

Requirements: Rust 1.75 or newer. The only dependency is `memmap2` for read-only mapping.

```bash
cargo build --release
cargo test
cargo run --release --bin bench
```

## Usage

```bash
# Write a deterministic example checkpoint
cargo run --release -- demo --index /tmp/model.index --max-shard-bytes 1024

# Inspect metadata
cargo run --release -- inspect --index /tmp/model.index

# Verify checksums
cargo run --release -- verify --index /tmp/model.index

# Extract a tensor as raw little-endian f32
cargo run --release -- extract --index /tmp/model.index --tensor embedding --out emb.f32
```

Example output is **illustrative** and was not produced by running the code:

```text
index=/tmp/model.index generation=123456789 shards=2 tensors=3
name=embedding shape=[8, 8] shard=0 offset=0 bytes=256 crc32c=1a2b3c4d
name=weight shape=[4, 4] shard=1 offset=0 bytes=64 crc32c=...
name=bias shape=[4] shard=1 offset=64 bytes=16 crc32c=...
verified tensors=3
```

## File layout

```text
model.index
model.shard<generation>_0
model.shard<generation>_1
...
```

The index is a little-endian binary file; see [`docs/FORMAT.md`](docs/FORMAT.md).

## Tests

```bash
cargo test
```

Coverage includes:

- CRC32C against the standard `123456789` vector;
- index round-trip, truncation, and malformed magic;
- multi-shard planning and writer/reader round-trips;
- tensor extraction, missing tensors, and raw byte lengths;
- shard corruption detected by checksum;
- generation changes on rewrite and empty-input rejection.

Tests were authored but not executed in the authoring environment; no pass claim is made.

## Benchmarks

```bash
cargo run --release --bin bench
```

The benchmark writes and verifies eight 64x64 f32 tensors, reporting median and p95 write
and read/verify time as CSV. Results depend on filesystem and hardware; no numbers are
checked in.

## Limitations

- `f32` only; no other dtypes, quantization, or compression.
- No tensor slicing, chunked reads, or lazy loading beyond mmap.
- Old generations are not garbage-collected.
- A crash can leave `.tmp` files and unreferenced shards; the previous index remains
  usable, but cleanup is manual.
- No distributed or network filesystem guarantees.
- The index itself is not checksummed as a whole; tensor CRCs are.

## Future work

- Garbage collection for old generations and temp files.
- Additional dtypes and optional compression.
- Checksummed index footer.
- Streaming tensor iterators and partial reads.
- Compatibility tests against safetensors-like layouts.

## Project status

Initial implementation. Source, tests, benchmarks, and documentation were authored without
building or executing the project. CI compiles, lints, and tests on push. All example
numbers are illustrative.

## License

MIT. See [LICENSE](LICENSE).
