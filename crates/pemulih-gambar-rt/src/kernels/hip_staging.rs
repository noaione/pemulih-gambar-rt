//! Lazy session-owned pinned host staging for direct HIP host runs.

use pemulih_gambar_hip::{Device, PinnedBuffer};

use crate::error::{InferError, Result};

#[derive(Default)]
pub(crate) struct HostStaging {
    input: Option<PinnedBuffer>,
    output: Option<PinnedBuffer>,
}

impl HostStaging {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn ensure(
        &mut self,
        device: Device,
        input_bytes: usize,
        output_bytes: usize,
    ) -> Result<()> {
        let grow = |slot: &mut Option<PinnedBuffer>, bytes: usize| -> Result<()> {
            if slot.as_ref().is_none_or(|buffer| buffer.capacity() < bytes) {
                *slot = Some(PinnedBuffer::new(device, bytes.max(1)).map_err(InferError::from)?);
            }
            Ok(())
        };
        grow(&mut self.input, input_bytes)?;
        grow(&mut self.output, output_bytes)?;
        Ok(())
    }

    pub(crate) fn parts(&mut self) -> (&mut PinnedBuffer, &mut PinnedBuffer) {
        (
            self.input
                .as_mut()
                .expect("prepared HIP host input staging"),
            self.output
                .as_mut()
                .expect("prepared HIP host output staging"),
        )
    }
}
