use crate::{CommonError, Result};

/// Little-endian cursor over an immutable byte slice.
#[derive(Debug, Clone, Copy)]
pub struct BinaryReader<'a> {
    remaining: &'a [u8],
}

impl<'a> BinaryReader<'a> {
    pub const fn new(bytes: &'a [u8]) -> Self {
        Self { remaining: bytes }
    }

    pub const fn remaining_len(&self) -> usize {
        self.remaining.len()
    }

    pub const fn is_empty(&self) -> bool {
        self.remaining.is_empty()
    }

    pub fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        if len > self.remaining.len() {
            return Err(CommonError::InvalidFormat("Truncated binary data".into()));
        }
        let (head, tail) = self.remaining.split_at(len);
        self.remaining = tail;
        Ok(head)
    }

    fn take_array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let (head, tail) = self
            .remaining
            .split_first_chunk::<N>()
            .ok_or_else(|| CommonError::InvalidFormat("Truncated binary data".into()))?;
        self.remaining = tail;
        Ok(*head)
    }

    pub fn read_u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    pub fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take_array()?))
    }

    pub fn read_i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.take_array()?))
    }

    pub fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take_array()?))
    }

    pub fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take_array()?))
    }
}

/// IEEE binary16 with round-to-nearest-even, matching `__float2half_rn`.
pub fn float_to_half(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let magnitude = bits & 0x7fff_ffff;
    if magnitude >= 0x7f80_0000 {
        return sign | 0x7c00 | if magnitude > 0x7f80_0000 { 0x0200 } else { 0 };
    }
    if magnitude >= 0x477f_f000 {
        return sign | 0x7c00;
    }
    if magnitude < 0x3880_0000 {
        if magnitude < 0x3300_0000 {
            return sign;
        }
        let exponent = magnitude >> 23;
        let mantissa = (magnitude & 0x007f_ffff) | 0x0080_0000;
        let shift = 126 - exponent;
        let mut result = mantissa >> shift;
        let rest = mantissa & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if rest > halfway || (rest == halfway && (result & 1) != 0) {
            result += 1;
        }
        // At most 0x0400 here, so it always fits.
        return sign | u16::try_from(result).unwrap_or(0x7c00);
    }
    let mut result = (magnitude - 0x3800_0000) >> 13;
    let rest = magnitude & 0x1fff;
    if rest > 0x1000 || (rest == 0x1000 && (result & 1) != 0) {
        result += 1;
    }
    // At most 0x7c00 (infinity), so it always fits.
    sign | u16::try_from(result).unwrap_or(0x7c00)
}
