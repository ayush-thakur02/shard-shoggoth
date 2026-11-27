// SPDX-License-Identifier: MIT
//! Binary index format shared by the writer and reader.

use std::io::{Read, Write};

use crate::{Error, Result};

pub const MAGIC: &[u8; 8] = b"SHRDIDX1";
pub const VERSION: u32 = 1;
pub const DTYPE_F32: u8 = 0;

#[derive(Clone, Debug, PartialEq)]
pub struct TensorEntry {
    pub name: String,
    pub shape: Vec<usize>,
    pub shard: u32,
    pub offset: u64,
    pub bytes: u64,
    pub crc32c: u32,
}

impl TensorEntry {
    pub fn elements(&self) -> Result<usize> {
        self.shape
            .iter()
            .try_fold(1usize, |acc, dim| acc.checked_mul(*dim))
            .ok_or_else(|| Error::Format("tensor shape overflows".to_string()))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Index {
    pub generation: u32,
    pub shards: u32,
    pub entries: Vec<TensorEntry>,
}

pub fn write_index<W: Write>(writer: &mut W, index: &Index) -> Result<()> {
    if index.shards == 0 {
        return Err(Error::input("index must reference at least one shard"));
    }
    writer
        .write_all(MAGIC)
        .map_err(|error| Error::Io(error.to_string()))?;
    write_u32(writer, VERSION)?;
    write_u32(writer, index.entries.len() as u32)?;
    write_u32(writer, index.shards)?;
    write_u32(writer, index.generation)?;
    for entry in &index.entries {
        if entry.name.len() > u16::MAX as usize {
            return Err(Error::input("tensor name is too long"));
        }
        if entry.shape.len() > u8::MAX as usize {
            return Err(Error::input("tensor rank is too large"));
        }
        write_u16(writer, entry.name.len() as u16)?;
        writer
            .write_all(entry.name.as_bytes())
            .map_err(|error| Error::Io(error.to_string()))?;
        writer
            .write_all(&[DTYPE_F32, entry.shape.len() as u8])
            .map_err(|error| Error::Io(error.to_string()))?;
        for dim in &entry.shape {
            write_u64(writer, *dim as u64)?;
        }
        write_u32(writer, entry.shard)?;
        write_u64(writer, entry.offset)?;
        write_u64(writer, entry.bytes)?;
        write_u32(writer, entry.crc32c)?;
        write_u32(writer, 0)?;
    }
    writer.flush().map_err(|error| Error::Io(error.to_string()))
}

pub fn read_index<R: Read>(reader: &mut R) -> Result<Index> {
    let mut magic = [0u8; 8];
    reader
        .read_exact(&mut magic)
        .map_err(|error| Error::Io(error.to_string()))?;
    if magic != *MAGIC {
        return Err(Error::Format("unrecognized checkpoint index magic".to_string()));
    }
    let version = read_u32(reader)?;
    if version != VERSION {
        return Err(Error::Format(format!("unsupported index version {version}")));
    }
    let tensor_count = read_u32(reader)? as usize;
    let shards = read_u32(reader)?;
    let generation = read_u32(reader)?;
    if tensor_count == 0 || shards == 0 {
        return Err(Error::Format("index has no tensors or shards".to_string()));
    }
    let mut entries = Vec::with_capacity(tensor_count);
    for _ in 0..tensor_count {
        let name_len = read_u16(reader)? as usize;
        let mut name_bytes = vec![0u8; name_len];
        reader
            .read_exact(&mut name_bytes)
            .map_err(|error| Error::Io(error.to_string()))?;
        let name = String::from_utf8(name_bytes)
            .map_err(|_| Error::Format("tensor name is not UTF-8".to_string()))?;
        let mut dtype_rank = [0u8; 2];
        reader
            .read_exact(&mut dtype_rank)
            .map_err(|error| Error::Io(error.to_string()))?;
        if dtype_rank[0] != DTYPE_F32 {
            return Err(Error::Format("unsupported tensor dtype".to_string()));
        }
        let rank = dtype_rank[1] as usize;
        if rank == 0 {
            return Err(Error::Format("tensor rank must be positive".to_string()));
        }
        let mut shape = Vec::with_capacity(rank);
        for _ in 0..rank {
            let dim = read_u64(reader)?;
            if dim == 0 || dim > usize::MAX as u64 {
                return Err(Error::Format("invalid tensor dimension".to_string()));
            }
            shape.push(dim as usize);
        }
        let shard = read_u32(reader)?;
        let offset = read_u64(reader)?;
        let bytes = read_u64(reader)?;
        let crc32c = read_u32(reader)?;
        let _reserved = read_u32(reader)?;
        if shard >= shards {
            return Err(Error::Format("tensor references an unknown shard".to_string()));
        }
        entries.push(TensorEntry {
            name,
            shape,
            shard,
            offset,
            bytes,
            crc32c,
        });
    }
    Ok(Index {
        generation,
        shards,
        entries,
    })
}

fn write_u16<W: Write>(writer: &mut W, value: u16) -> Result<()> {
    writer
        .write_all(&value.to_le_bytes())
        .map_err(|error| Error::Io(error.to_string()))
}

fn write_u32<W: Write>(writer: &mut W, value: u32) -> Result<()> {
    writer
        .write_all(&value.to_le_bytes())
        .map_err(|error| Error::Io(error.to_string()))
}

fn write_u64<W: Write>(writer: &mut W, value: u64) -> Result<()> {
    writer
        .write_all(&value.to_le_bytes())
        .map_err(|error| Error::Io(error.to_string()))
}

fn read_u16<R: Read>(reader: &mut R) -> Result<u16> {
    let mut bytes = [0u8; 2];
    reader
        .read_exact(&mut bytes)
        .map_err(|error| Error::Io(error.to_string()))?;
    Ok(u16::from_le_bytes(bytes))
}

fn read_u32<R: Read>(reader: &mut R) -> Result<u32> {
    let mut bytes = [0u8; 4];
    reader
        .read_exact(&mut bytes)
        .map_err(|error| Error::Io(error.to_string()))?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64<R: Read>(reader: &mut R) -> Result<u64> {
    let mut bytes = [0u8; 8];
    reader
        .read_exact(&mut bytes)
        .map_err(|error| Error::Io(error.to_string()))?;
    Ok(u64::from_le_bytes(bytes))
}
