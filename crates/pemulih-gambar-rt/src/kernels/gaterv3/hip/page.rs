//! HIP execution of the shared page walk. Page I/O is staged once on the host.

use std::ffi::{CStr, c_void};
use std::ptr;

use pemulih_gambar_common::tiling::TileGroup;
use pemulih_gambar_hip::{DeviceBuffer, PinnedBuffer};

pub(super) struct PageMemory {
    pub(super) arena: Option<DeviceBuffer>,
    pub(super) host: Option<PinnedBuffer>,
}

use super::{HipSession, hip_error};
use crate::error::{InferError, Result};
use crate::tiler::PageBuffers;
use crate::tiling::{BlendRegion, PagePlan, PageWalk, TileGrid, TileOps};

const THREADS: u32 = 256;
const _: () = assert!(size_of::<TileGrid>() == 27 * size_of::<i32>());

pub(super) fn run(session: &mut HipSession, page: PageBuffers<'_>, plan: &PagePlan) -> Result<()> {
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
        session.prepare(plan.plan.groups[0].shape)?;
        session.device.select().map_err(hip_error)?;

        // SAFETY: All page operations are ordered on the session stream. We drain
        // it even on a partial failure before reading or freeing the page buffers.
        let enqueued = (|| unsafe {
            host.write(&page.input[..plan.source_size]);
            session
                .stream
                .upload_at(&mut arena, source, &host, plan.source_size)
                .map_err(hip_error)?;
            if plan.sum_size != 0 {
                session
                    .stream
                    .zero_at(&mut arena, sums, plan.sum_size)
                    .map_err(hip_error)?;
                session
                    .stream
                    .zero_at(&mut arena, weights, plan.weight_size)
                    .map_err(hip_error)?;
            }
            if plan.ring_strip {
                session
                    .stream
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
                .stream
                .download_at(&mut host, &arena, result, plan.result_size)
                .map_err(hip_error)
        })();
        let synchronized = session.stream.synchronize().map_err(hip_error);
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

struct HipPage<'s> {
    session: &'s mut HipSession,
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
        $self.dispatch($kernel, $groups, &mut [$(ptr::from_mut(&mut {$arg}).cast::<c_void>()),+])
    };
}

impl HipPage<'_> {
    fn dispatch(&self, name: &CStr, grid: [u32; 3], args: &mut [*mut c_void]) -> Result<()> {
        let kernel = self.session.module.kernel(name).map_err(hip_error)?;
        // SAFETY: TileGrid has the shared C layout. PageWalk bounds the dispatch
        // to the selected tile group and page. Buffers remain live until the stream drains.
        unsafe {
            self.session
                .stream
                .launch(kernel, grid, [THREADS, 1, 1], args)
        }
        .map_err(hip_error)
    }
}

impl TileOps for HipPage<'_> {
    fn begin_group(&mut self, _: bool, group: &TileGroup) -> Result<()> {
        // On a cache miss preparation can evict a graph or grow the shared
        // arena. Earlier enqueues must finish before that happens.
        if !self
            .session
            .plans
            .iter()
            .any(|(shape, _, _)| *shape == group.shape)
        {
            self.session.stream.synchronize().map_err(hip_error)?;
        }
        self.session.prepare(group.shape)
    }

    fn extract(&mut self, grid: &TileGrid, column: i32, row: i32, real: i32) -> Result<()> {
        let input = self.session.plans[0].1.input_ptr();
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
        // SAFETY: All launches share the session stream. Cache misses drain it
        // before eviction, and the caller drains it before releasing page storage.
        unsafe { self.session.plans[0].1.enqueue(&self.session.stream) }.map_err(hip_error)
    }

    fn copy(&mut self, grid: &TileGrid, column: i32, row: i32, real: i32) -> Result<()> {
        let output = self.session.plans[0].1.output_ptr();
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
        let output = self.session.plans[0].1.output_ptr();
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
