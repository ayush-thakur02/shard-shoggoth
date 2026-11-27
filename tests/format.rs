// SPDX-License-Identifier: MIT
//! Index serialization tests.

use shard_shoggoth::format::{read_index, write_index, Index, TensorEntry};

fn sample_index() -> Index {
    Index {
        generation: 7,
        shards: 2,
        entries: vec![
            TensorEntry {
                name: "embedding".to_string(),
                shape: vec![8, 8],
                shard: 0,
                offset: 0,
                bytes: 256,
                crc32c: 0x1234_5678,
            },
            TensorEntry {
                name: "bias".to_string(),
                shape: vec![4],
                shard: 1,
                offset: 64,
                bytes: 16,
                crc32c: 0x0bad_f00d,
            },
        ],
    }
}

#[test]
fn index_round_trip() {
    let index = sample_index();
    let mut bytes = Vec::new();
    write_index(&mut bytes, &index).unwrap();
    let decoded = read_index(&mut bytes.as_slice()).unwrap();
    assert_eq!(index, decoded);
}

#[test]
fn malformed_index_is_rejected() {
    assert!(read_index(&mut b"not-an-index".as_slice()).is_err());
    let mut bytes = Vec::new();
    write_index(&mut bytes, &sample_index()).unwrap();
    bytes.truncate(bytes.len() - 3);
    assert!(read_index(&mut bytes.as_slice()).is_err());
}

#[test]
fn tensor_entry_element_count() {
    let entry = &sample_index().entries[0];
    assert_eq!(entry.elements().unwrap(), 64);
}
