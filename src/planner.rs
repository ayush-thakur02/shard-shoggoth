// SPDX-License-Identifier: MIT
//! Shard planning and tensor specifications.

use crate::{Error, Result};

#[derive(Clone, Debug)]
pub struct TensorSpec {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl TensorSpec {
    pub fn new(name: impl Into<String>, shape: Vec<usize>, data: Vec<f32>) -> Result<Self> {
        let name = name.into();
        if name.is_empty() || data.is_empty() {
            return Err(Error::input("tensor name and data must not be empty"));
        }
        let elements = shape
            .iter()
            .try_fold(1usize, |acc, dim| acc.checked_mul(*dim))
            .ok_or_else(|| Error::input("tensor shape overflows"))?;
        if elements != data.len() {
            return Err(Error::input("tensor shape and data length differ"));
        }
        Ok(Self { name, shape, data })
    }

    pub fn bytes(&self) -> u64 {
        self.data.len() as u64 * 4
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Placement {
    pub tensor: usize,
    pub offset: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ShardPlan {
    pub placements: Vec<Placement>,
}

pub const ALIGNMENT: u64 = 64;

pub fn align_up(value: u64, alignment: u64) -> u64 {
    if alignment == 0 {
        value
    } else {
        (value / alignment + u64::from(value % alignment != 0)) * alignment
    }
}

pub fn plan_shards(tensors: &[TensorSpec], max_shard_bytes: u64) -> Result<Vec<ShardPlan>> {
    if tensors.is_empty() {
        return Err(Error::input("at least one tensor is required"));
    }
    if max_shard_bytes == 0 {
        return Err(Error::input("max_shard_bytes must be positive"));
    }
    let mut plans = vec![ShardPlan {
        placements: Vec::new(),
    }];
    let mut offset = 0u64;
    for (index, tensor) in tensors.iter().enumerate() {
        let size = align_up(tensor.bytes(), ALIGNMENT);
        let current = plans.last_mut().expect("at least one shard plan");
        if !current.placements.is_empty() && offset + size > max_shard_bytes {
            plans.push(ShardPlan {
                placements: Vec::new(),
            });
            offset = 0;
        }
        let current = plans.last_mut().expect("at least one shard plan");
        current.placements.push(Placement {
            tensor: index,
            offset,
        });
        offset += size;
    }
    Ok(plans)
}
