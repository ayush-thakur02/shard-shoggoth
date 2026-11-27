// SPDX-License-Identifier: MIT
//! Memory-mapped checkpoint reader with checksum verification.

use std::collections::HashSet;
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

use memmap2::Mmap;

use crate::crc::crc32c;
use crate::format::{read_index, Index, TensorEntry};
use crate::writer::shard_path;
use crate::{Error, Result};

#[derive(Clone, Debug, PartialEq)]
pub struct TensorData {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

pub struct Checkpoint {
    index_path: PathBuf,
    index: Index,
    shards: Vec<Mmap>,
}

impl Checkpoint {
    pub fn open(index_path: &Path) -> Result<Self> {
        let file = File::open(index_path).map_err(|error| Error::Io(error.to_string()))?;
        let mut reader = BufReader::new(file);
        let index = read_index(&mut reader)?;
        let mut shards = Vec::with_capacity(index.shards as usize);
        for shard in 0..index.shards as usize {
            let path = shard_path(index_path, index.generation, shard)?;
            let file = File::open(&path).map_err(|error| Error::Io(error.to_string()))?;
            // SAFETY: the files are opened read-only, are not truncated or
            // written by this crate while mapped, and the mapping is owned by
            // the returned Checkpoint for its entire lifetime. Callers must not
            // mutate or truncate shard files while a Checkpoint is alive.
            let mapped = unsafe { Mmap::map(&file) }
                .map_err(|error| Error::Io(error.to_string()))?;
            shards.push(mapped);
        }
        let mut names = HashSet::new();
        for entry in &index.entries {
            if !names.insert(entry.name.clone()) {
                return Err(Error::Format("duplicate tensor name".to_string()));
            }
            let elements = entry.elements()?;
            if elements as u64 * 4 != entry.bytes {
                return Err(Error::Format("tensor byte length disagrees with shape".to_string()));
            }
            let end = entry
                .offset
                .checked_add(entry.bytes)
                .ok_or_else(|| Error::Format("tensor range overflows".to_string()))?;
            let shard = shards
                .get(entry.shard as usize)
                .ok_or_else(|| Error::Format("tensor shard is missing".to_string()))?;
            if end > shard.len() as u64 {
                return Err(Error::Format("tensor range exceeds its shard".to_string()));
            }
        }
        Ok(Self {
            index_path: index_path.to_path_buf(),
            index,
            shards,
        })
    }

    pub fn index(&self) -> &Index {
        &self.index
    }

    pub fn index_path(&self) -> &Path {
        &self.index_path
    }

    pub fn entries(&self) -> &[TensorEntry] {
        &self.index.entries
    }

    pub fn entry(&self, name: &str) -> Option<&TensorEntry> {
        self.index.entries.iter().find(|entry| entry.name == name)
    }

    /// Zero-copy raw tensor bytes.
    pub fn raw(&self, name: &str) -> Result<Option<&[u8]>> {
        let Some(entry) = self.entry(name) else {
            return Ok(None);
        };
        let start = entry.offset as usize;
        let end = start + entry.bytes as usize;
        let shard = self
            .shards
            .get(entry.shard as usize)
            .ok_or_else(|| Error::Format("tensor shard is missing".to_string()))?;
        Ok(Some(&shard[start..end]))
    }

    pub fn tensor(&self, name: &str) -> Result<Option<TensorData>> {
        let Some(entry) = self.entry(name) else {
            return Ok(None);
        };
        let Some(bytes) = self.raw(name)? else {
            return Ok(None);
        };
        let mut data = Vec::with_capacity(entry.elements()?);
        for chunk in bytes.chunks_exact(4) {
            data.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(Some(TensorData {
            shape: entry.shape.clone(),
            data,
        }))
    }

    pub fn verify(&self) -> Result<()> {
        for entry in &self.index.entries {
            let bytes = self
                .raw(&entry.name)?
                .ok_or_else(|| Error::Format("tensor disappeared during verification".to_string()))?;
            let actual = crc32c(bytes);
            if actual != entry.crc32c {
                return Err(Error::Checksum {
                    tensor: entry.name.clone(),
                    expected: entry.crc32c,
                    actual,
                });
            }
        }
        Ok(())
    }
}
