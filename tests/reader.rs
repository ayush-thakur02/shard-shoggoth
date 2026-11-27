// SPDX-License-Identifier: MIT
//! Reader validation and corruption tests.

use std::fs::OpenOptions;
use std::io::{Seek, SeekFrom, Write};
use std::time::{SystemTime, UNIX_EPOCH};

use shard_shoggoth::planner::TensorSpec;
use shard_shoggoth::reader::Checkpoint;
use shard_shoggoth::writer::{shard_path, write_checkpoint};

fn path() -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir()
        .join(format!("shard-shoggoth-reader-{nanos}"))
        .join("model.index")
}

fn write() -> std::path::PathBuf {
    let index = path();
    let tensors = vec![
        TensorSpec::new("a", vec![4, 4], (0..16).map(|value| value as f32).collect())
            .unwrap(),
        TensorSpec::new("b", vec![8], vec![0.5; 8]).unwrap(),
    ];
    write_checkpoint(&index, &tensors, 128).unwrap();
    index
}

#[test]
fn corrupted_shard_fails_checksum() {
    let index = write();
    let (generation, shard, offset) = {
        let checkpoint = Checkpoint::open(&index).unwrap();
        let entry = checkpoint.entry("a").unwrap();
        (checkpoint.index().generation, entry.shard, entry.offset)
    };
    let shard_file = shard_path(&index, generation, shard as usize).unwrap();
    let mut file = OpenOptions::new().read(true).write(true).open(&shard_file).unwrap();
    file.seek(SeekFrom::Start(offset)).unwrap();
    file.write_all(&[0xff]).unwrap();
    file.sync_all().unwrap();
    let checkpoint = Checkpoint::open(&index).unwrap();
    assert!(checkpoint.verify().is_err());
    let _ = std::fs::remove_dir_all(index.parent().unwrap());
}

#[test]
fn truncated_index_is_rejected() {
    let index = write();
    let mut bytes = std::fs::read(&index).unwrap();
    bytes.truncate(6);
    std::fs::write(&index, bytes).unwrap();
    assert!(Checkpoint::open(&index).is_err());
    let _ = std::fs::remove_dir_all(index.parent().unwrap());
}

#[test]
fn missing_index_is_rejected() {
    let index = path();
    assert!(Checkpoint::open(&index).is_err());
}
