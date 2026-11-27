# shard-shoggoth format

All integers are little-endian. All tensor payloads are little-endian IEEE-754 `f32`.

## Index

```text
magic         8 bytes  "SHRDIDX1"
version       u32      1
tensor_count  u32
shard_count   u32
generation    u32
```

Then `tensor_count` entries:

```text
name_len      u16
name          name_len bytes (UTF-8)
dtype         u8       0 = f32
rank          u8
dims          u64[rank]
shard         u32
offset        u64      byte offset within the shard
bytes         u64      payload length; must equal product(dims) * 4
crc32c        u32      CRC32C of the raw payload bytes
reserved      u32
```

The index does not store shard paths. The reader derives:

```text
<index file stem>.shard<generation>_<shard>
```

in the same directory as the index.

## Shards

Each shard is a raw byte file. Tensors are placed at 64-byte-aligned offsets; gaps are
zero padding. The writer computes CRC32C over exactly the tensor's payload bytes.

## Write protocol

1. Plan tensor placement by target shard size.
2. Write each shard to `<shard>.tmp`, fsync it, then rename it to its generation-scoped
   final name.
3. Write the index to `<index>.tmp`, fsync it, then rename it to the index path.

Because shard names include a new generation, the old index continues to point at old
shard files until the new index rename succeeds. A crash before that rename leaves the
old checkpoint valid and leaves new-generation shards as garbage.

## Read and verify

`Checkpoint::open`:

- parses the index;
- opens and mmaps one file per shard;
- rejects duplicate names;
- checks that every tensor range is inside its shard;
- checks that byte length equals shape product times four.

`verify` recomputes each CRC32C and compares it with the index. `raw` returns a zero-copy
slice; `tensor` decodes into `Vec<f32>`.

## Limits

- No compression, no other dtypes, no per-block checksums.
- The index is not checksummed as a whole.
- Old generations and temp files require manual cleanup.
- Shard files must not be modified or truncated while a `Checkpoint` is mapped.
