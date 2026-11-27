// SPDX-License-Identifier: MIT
//! A small sharded checkpoint format with CRC32C checksums and memory-mapped
//! reads. The typed accessor copies into `f32`; raw tensor bytes are exposed
//! as a zero-copy slice.
//!
//! The reader uses `memmap2`, whose `Mmap::map` is an unsafe operation. The
//! call site documents the safety requirements; the rest of the crate contains
//! no unsafe code.

pub mod crc;
pub mod format;
pub mod planner;
pub mod reader;
pub mod writer;

use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    Format(String),
    InvalidInput(String),
    Io(String),
    Checksum { tensor: String, expected: u32, actual: u32 },
}

impl Error {
    pub fn input(message: impl Into<String>) -> Self {
        Self::InvalidInput(message.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Format(message) => write!(f, "format error: {message}"),
            Error::InvalidInput(message) => write!(f, "invalid input: {message}"),
            Error::Io(message) => write!(f, "io error: {message}"),
            Error::Checksum {
                tensor,
                expected,
                actual,
            } => write!(
                f,
                "checksum error for {tensor}: expected {expected:08x}, got {actual:08x}"
            ),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;
