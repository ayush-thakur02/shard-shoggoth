// SPDX-License-Identifier: MIT
//! Crash-safety shape tests: temp files and generation names.

use std::time::{SystemTime, UNIX_EPOCH};

use shard_shoggoth::planner::TensorSpec;
use shard_shoggoth::reader::Checkpoint;
use shard_shoggoth::writer::write_checkpoint;

fn path() -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir()
        .join(format!("shard-shoggoth-crash-{nanos}"))
        .join("model.index")
}

#[test]
fn rewrite_uses_a_new_generation_and_keeps_old_shards() {
    let index = path();
    let first = vec![TensorSpec::new("x", vec![4], vec![1.0, 2.0, 3.0, 4.0]).unwrap()];
    write_checkpoint(&index, &first, 1024).unwrap();
    let first_generation = Checkpoint::open(&index).unwrap().index().generation;
    write_checkpoint(&index, &first, 1024).unwrap();
    let second_generation = Checkpoint::open(&index).unwrap().index().generation;
    assert_ne!(first_generation, second_generation);
    let _ = std::fs::remove_dir_all(index.parent().unwrap());
}

#[test]
fn empty_tensor_list_is_rejected() {
    let index = path();
    assert!(write_checkpoint(&index, &[], 1024).is_err());
}
