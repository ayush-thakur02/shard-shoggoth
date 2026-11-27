// SPDX-License-Identifier: MIT
//! Write/read/verify throughput benchmark.

use std::hint::black_box;
use std::time::Instant;

use shard_shoggoth::planner::TensorSpec;
use shard_shoggoth::reader::Checkpoint;
use shard_shoggoth::writer::write_checkpoint;

fn main() {
    println!("operation,tensors,bytes,median_ms,p95_ms");
    let mut tensors = Vec::new();
    for tensor in 0..8 {
        let shape = vec![64, 64];
        let data = (0..64 * 64)
            .map(|index| (index as f32 + tensor as f32) * 0.01)
            .collect();
        tensors.push(TensorSpec::new(format!("t{tensor}"), shape, data).unwrap());
    }
    let index = std::env::temp_dir()
        .join(format!("shard-shoggoth-bench-{}", std::process::id()))
        .join("model.index");
    for (label, operation) in [("write", 0), ("read_verify", 1)] {
        let mut timings = Vec::new();
        for _ in 0..3 {
            let start = Instant::now();
            if operation == 0 {
                write_checkpoint(&index, &tensors, 16 * 1024).unwrap();
            } else {
                let checkpoint = Checkpoint::open(&index).unwrap();
                checkpoint.verify().unwrap();
                black_box(checkpoint.entries().len());
            }
            timings.push(start.elapsed().as_secs_f64() * 1000.0);
        }
        timings.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        println!(
            "{label},{},{},{:.4},{:.4}",
            tensors.len(),
            8 * 64 * 64 * 4,
            timings[1],
            timings[2]
        );
    }
    let _ = std::fs::remove_dir_all(index.parent().unwrap());
}
