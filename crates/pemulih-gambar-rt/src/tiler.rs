#[cfg(feature = "cuda")]
mod cuda;
#[cfg(feature = "cuda")]
pub use cuda::{PageTiler, run_tiled};

/// Host page and result buffers for tiled inference; both are interleaved HWC.
pub struct PageBuffers<'a> {
    pub height: u32,
    pub width: u32,
    pub input: &'a [u8],
    pub output: &'a mut [u8],
}
