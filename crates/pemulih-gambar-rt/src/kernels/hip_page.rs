//! Reusable HIP execution of the shared page walk for model families that
//! expose a single plan with fixed input/output device buffers.

use std::ffi::{CStr, c_void};
use std::ptr;

use pemulih_gambar_common::Shape;
use pemulih_gambar_common::tiling::TileGroup;
use pemulih_gambar_hip::{Device, DeviceBuffer, PinnedBuffer, Stream};

use crate::error::{InferError, Result};
use crate::tiler::PageBuffers;
use crate::tiling::{BlendRegion, PagePlan, PageWalk, TileGrid, TileOps};

const THREADS: u32 = 256;
const _: () = assert!(size_of::<TileGrid>() == 27 * size_of::<i32>());

pub(crate) struct PageMemory {
    pub(crate) arena: Option<DeviceBuffer>,
    pub(crate) host: Option<PinnedBuffer>,
}

impl Default for PageMemory {
    fn default() -> Self {
        Self {
            arena: None,
            host: None,
        }
    }
}

pub(crate) trait HipTilerSession {
    fn page_device(&self) -> Device;
    fn page_stream(&self) -> &Stream;
    fn page_prepared(&self, shape: Shape) -> bool;
    fn page_prepare(&mut self, shape: Shape) -> Result<()>;
    fn page_sync(&mut self) -> Result<()>;
    fn page_model_ptrs(&mut self) -> (*mut c_void, *mut c_void);
    fn page_enqueue(&mut self) -> Result<()>;
    fn page_launch(&self, name: &CStr, grid: [u32; 3], args: &mut [*mut c_void]) -> Result<()>;
    fn take_page_arena(&mut self, bytes: usize) -> Result<DeviceBuffer>;
    fn take_page_host(&mut self, bytes: usize) -> Result<PinnedBuffer>;
    fn restore_page_memory(&mut self, memory: PageMemory);
}

fn hip_error(error: pemulih_gambar_hip::Error) -> InferError {
    if error.is_out_of_memory() {
        InferError::OutOfMemory(error.to_string())
    } else {
        InferError::InvalidArgument(error.to_string())
    }
}

pub(crate) fn run<S: HipTilerSession>(
    session: &mut S,
    page: PageBuffers<'_>,
    plan: &PagePlan,
) -> Result<()> {
    let mut bytes = 0usize;
    let mut reserve = |size: usize| -> Result<usize> {
        let offset = bytes;
        bytes = bytes
            .checked_add(
                size.checked_next_multiple_of(256)
                    .ok_or_else(size_overflow)?,
            )
            .ok_or_else(size_overflow)?;
        Ok(offset)
    };
    let source = reserve(plan.source_size)?;
    let sums = reserve(plan.sum_size)?;
    let weights = reserve(plan.weight_size)?;
    let result = if plan.reuse_sums {
        sums
    } else {
        reserve(plan.result_size)?
    };
    let host_bytes = plan.source_size.max(plan.result_size);
    let mut arena = session.take_page_arena(bytes)?;
    let mut host = session.take_page_host(host_bytes)?;
    let outcome = (|| -> Result<()> {
        session.page_prepare(plan.plan.groups[0].shape)?;
        session.page_device().select().map_err(hip_error)?;

        // SAFETY: All page operations are ordered on the session stream. We
        // drain it even on a partial failure before reading or freeing buffers.
        let enqueued = (|| unsafe {
            host.write(&page.input[..plan.source_size]);
            session
                .page_stream()
                .upload_at(&mut arena, source, &host, plan.source_size)
                .map_err(hip_error)?;
            if plan.sum_size != 0 {
                session
                    .page_stream()
                    .zero_at(&mut arena, sums, plan.sum_size)
                    .map_err(hip_error)?;
                session
                    .page_stream()
                    .zero_at(&mut arena, weights, plan.weight_size)
                    .map_err(hip_error)?;
            }
            if plan.ring_strip {
                session
                    .page_stream()
                    .zero_at(&mut arena, result, plan.result_size)
                    .map_err(hip_error)?;
            }
            PageWalk::new(plan).run(&mut HipPage {
                session,
                page: arena.at(source),
                sums: arena.at(sums),
                weights: arena.at(weights),
                result: arena.at(result),
                pixels: plan.num_pixels,
            })?;
            session
                .page_stream()
                .download_at(&mut host, &arena, result, plan.result_size)
                .map_err(hip_error)
        })();
        let synchronized = session.page_sync();
        enqueued?;
        synchronized?;
        // SAFETY: The completed device-to-host copy initialized the result prefix.
        unsafe { host.read(&mut page.output[..plan.result_size]) };
        Ok(())
    })();
    session.restore_page_memory(PageMemory {
        arena: Some(arena),
        host: Some(host),
    });
    outcome
}

fn size_overflow() -> InferError {
    InferError::InvalidArgument("HIP tiling arena size overflow".into())
}

struct HipPage<'s, S: HipTilerSession> {
    session: &'s mut S,
    page: *mut c_void,
    sums: *mut c_void,
    weights: *mut c_void,
    result: *mut c_void,
    pixels: usize,
}

fn groups(x: usize, y: usize) -> [u32; 3] {
    [
        x.div_ceil(THREADS as usize).clamp(1, 65535) as u32,
        y.clamp(1, 65535) as u32,
        1,
    ]
}

macro_rules! dispatch {
    ($self:expr, $kernel:expr, $groups:expr, $($arg:expr),+ $(,)?) => {
        $self.session.page_launch(
            $kernel,
            $groups,
            &mut [$(ptr::from_mut(&mut {$arg}).cast::<c_void>()),+],
        )
    };
}

impl<S: HipTilerSession> TileOps for HipPage<'_, S> {
    fn begin_group(&mut self, _: bool, group: &TileGroup) -> Result<()> {
        if !self.session.page_prepared(group.shape) {
            self.session.page_sync()?;
        }
        self.session.page_prepare(group.shape)
    }

    fn extract(&mut self, grid: &TileGrid, column: i32, row: i32, real: i32) -> Result<()> {
        let (input, _) = self.session.page_model_ptrs();
        dispatch!(
            self,
            c"extract_tiles",
            groups(grid.input_plane()?, grid.batch as usize),
            *grid,
            self.page,
            input,
            column,
            row,
            real
        )
    }

    fn model(&mut self, _: &TileGroup) -> Result<()> {
        self.session.page_enqueue()
    }

    fn copy(&mut self, grid: &TileGrid, column: i32, row: i32, real: i32) -> Result<()> {
        let (_, output) = self.session.page_model_ptrs();
        dispatch!(
            self,
            c"copy_tiles",
            groups(grid.output_plane()?, real as usize),
            *grid,
            output,
            self.result,
            column,
            row,
            real
        )
    }

    fn blend(&mut self, grid: &TileGrid, region: BlendRegion) -> Result<()> {
        let (_, output) = self.session.page_model_ptrs();
        dispatch!(
            self,
            c"blend_tiles",
            groups(region.width as usize, (region.height as usize).div_ceil(16)),
            *grid,
            output,
            self.sums,
            self.weights,
            self.result,
            region.first,
            region.real,
            region.left,
            region.top,
            region.width,
            region.height
        )
    }

    fn finish_strip(&mut self, grid: &TileGrid, y_start: i32, rows: i32) -> Result<()> {
        dispatch!(
            self,
            c"finish_strip",
            groups((grid.width * grid.scale) as usize, rows as usize),
            *grid,
            self.sums,
            self.weights,
            self.result,
            y_start,
            rows
        )
    }

    fn finish(&mut self, grid: &TileGrid) -> Result<()> {
        dispatch!(
            self,
            c"finish_page",
            groups(self.pixels, 1),
            *grid,
            self.sums,
            self.weights,
            self.result
        )
    }
}
