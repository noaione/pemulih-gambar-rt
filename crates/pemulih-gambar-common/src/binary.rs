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
