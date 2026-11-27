// SPDX-License-Identifier: MIT
//! Checkpoint writer with per-generation shard names and atomic index rename.

use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::crc::crc32c;
use crate::format::{write_index, Index, TensorEntry};
use crate::planner::{align_up, plan_shards, TensorSpec, ALIGNMENT};
use crate::{Error, Result};

static GENERATION: AtomicU32 = AtomicU32::new(0);

pub fn shard_path(index_path: &Path, generation: u32, shard: usize) -> Result<PathBuf> {
    let stem = index_path
        .file_stem()
        .and_then(|value| value.to_str())
        .ok_or_else(|| Error::input("index path needs a file stem"))?;
    Ok(index_path.with_file_name(format!("{stem}.shard{generation}_{shard}")))
}

fn temporary(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".tmp");
    PathBuf::from(name)
}

fn tensor_bytes(tensor: &TensorSpec) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(tensor.data.len() * 4);
    for value in &tensor.data {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

/// Writes all shards and then atomically renames the index. Shard names include
/// a generation, so an old index continues to reference the old shard files
/// until the new index is in place.
pub fn write_checkpoint(
    index_path: &Path,
    tensors: &[TensorSpec],
    max_shard_bytes: u64,
) -> Result<()> {
    if let Some(parent) = index_path.parent() {
        fs::create_dir_all(parent).map_err(|error| Error::Io(error.to_string()))?;
    }
    let plans = plan_shards(tensors, max_shard_bytes)?;
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.subsec_nanos())
        .unwrap_or(1);
    let counter = GENERATION.fetch_add(1, Ordering::Relaxed);
    let generation = (nanos ^ counter.wrapping_mul(2_654_435_761)).max(1);
    let encoded: Vec<Vec<u8>> = tensors.iter().map(tensor_bytes).collect();
    let mut entries = Vec::with_capacity(tensors.len());

    for (shard_index, plan) in plans.iter().enumerate() {
        let final_path = shard_path(index_path, generation, shard_index)?;
        let temp_path = temporary(&final_path);
        let file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&temp_path)
            .map_err(|error| Error::Io(error.to_string()))?;
        let mut writer = BufWriter::new(file);
        let mut written = 0u64;
        for placement in &plan.placements {
            let tensor = &tensors[placement.tensor];
            if placement.offset < written {
                return Err(Error::Format("shard placement goes backwards".to_string()));
            }
            let padding = placement.offset - written;
            if padding > 0 {
                let zeros = vec![0u8; padding as usize];
                writer
                    .write_all(&zeros)
                    .map_err(|error| Error::Io(error.to_string()))?;
                written += padding;
            }
            let bytes = &encoded[placement.tensor];
            writer
                .write_all(bytes)
                .map_err(|error| Error::Io(error.to_string()))?;
            written += bytes.len() as u64;
            entries.push(TensorEntry {
                name: tensor.name.clone(),
                shape: tensor.shape.clone(),
                shard: shard_index as u32,
                offset: placement.offset,
                bytes: bytes.len() as u64,
                crc32c: crc32c(bytes),
            });
        }
        writer.flush().map_err(|error| Error::Io(error.to_string()))?;
        let file = writer
            .into_inner()
            .map_err(|error| Error::Io(error.to_string()))?;
        file.sync_all().map_err(|error| Error::Io(error.to_string()))?;
        fs::rename(&temp_path, &final_path).map_err(|error| Error::Io(error.to_string()))?;
    }

    let index = Index {
        generation,
        shards: plans.len() as u32,
        entries,
    };
    let temp_index = temporary(index_path);
    {
        let file = File::create(&temp_index).map_err(|error| Error::Io(error.to_string()))?;
        let mut writer = BufWriter::new(file);
        write_index(&mut writer, &index)?;
        writer.flush().map_err(|error| Error::Io(error.to_string()))?;
        let file = writer
            .into_inner()
            .map_err(|error| Error::Io(error.to_string()))?;
        file.sync_all().map_err(|error| Error::Io(error.to_string()))?;
    }
    fs::rename(&temp_index, index_path).map_err(|error| Error::Io(error.to_string()))?;
    Ok(())
}

pub fn aligned_bytes(tensor: &TensorSpec) -> u64 {
    align_up(tensor.bytes(), ALIGNMENT)
}
