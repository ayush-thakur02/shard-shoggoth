// SPDX-License-Identifier: MIT
//! Writer/reader round-trip tests.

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
        .join(format!("shard-shoggoth-{nanos}"))
        .join("model.index")
}

fn tensors() -> Vec<TensorSpec> {
    vec![
        TensorSpec::new(
            "embedding",
            vec![4, 3],
            (0..12).map(|index| index as f32 * 0.5).collect(),
        )
        .unwrap(),
        TensorSpec::new("bias", vec![4], vec![1.0, -1.0, 0.5, 0.25]).unwrap(),
        TensorSpec::new(
            "weight",
            vec![3, 2],
            vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        )
        .unwrap(),
    ]
}

#[test]
fn round_trip_tensors_and_checksums() {
    let index = path();
    write_checkpoint(&index, &tensors(), 128).unwrap();
    let checkpoint = Checkpoint::open(&index).unwrap();
    assert!(checkpoint.index().shards >= 1);
    assert_eq!(checkpoint.entries().len(), 3);
    checkpoint.verify().unwrap();
    let embedding = checkpoint.tensor("embedding").unwrap().unwrap();
    assert_eq!(embedding.shape, vec![4, 3]);
    assert_eq!(embedding.data.len(), 12);
    assert!((embedding.data[3] - 1.5).abs() < 1e-6);
    assert!(checkpoint.raw("bias").unwrap().unwrap().len() == 16);
    assert!(checkpoint.tensor("missing").unwrap().is_none());
    let _ = std::fs::remove_dir_all(index.parent().unwrap());
}

#[test]
fn multiple_shards_are_planned() {
    let index = path();
    write_checkpoint(&index, &tensors(), 64).unwrap();
    let checkpoint = Checkpoint::open(&index).unwrap();
    assert!(checkpoint.index().shards > 1);
    checkpoint.verify().unwrap();
    let _ = std::fs::remove_dir_all(index.parent().unwrap());
}
