// SPDX-License-Identifier: MIT
//! CRC32C (Castagnoli) with a runtime-built table.

use std::sync::OnceLock;

static TABLE: OnceLock<[u32; 256]> = OnceLock::new();

fn table() -> &'static [u32; 256] {
    TABLE.get_or_init(|| {
        let mut values = [0u32; 256];
        for index in 0..256u32 {
            let mut crc = index;
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    (crc >> 1) ^ 0x82f6_3b78
                } else {
                    crc >> 1
                };
            }
            values[index as usize] = crc;
        }
        values
    })
}

pub fn crc32c(bytes: &[u8]) -> u32 {
    let table = table();
    let mut crc = 0xffff_ffffu32;
    for byte in bytes {
        crc = table[((crc ^ u32::from(*byte)) & 0xff) as usize] ^ (crc >> 8);
    }
    crc ^ 0xffff_ffff
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_vector() {
        assert_eq!(crc32c(b"123456789"), 0xe306_9283);
    }

    #[test]
    fn empty_vector() {
        assert_eq!(crc32c(b""), 0);
    }
}
