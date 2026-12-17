//! Reusable HIP execution of the shared page walk for model families that
//! expose a single plan with fixed input/output device buffers.

use std::ffi::{CStr, c_void};
use std::ops::Range;
use std::ptr;

use pemulih_gambar_common::Shape;
use pemulih_gambar_common::tiling::TileGroup;
use pemulih_gambar_hip::{Device, DeviceBuffer, Event, KernelHandle, Module, PinnedBuffer, Stream};

use crate::error::{InferError, Result};
use crate::tiler::PageBuffers;
use crate::tiling::{BlendRegion, PagePlan, PageWalk, TileGrid, TileOps};

const THREADS: u32 = 256;
const _: () = assert!(size_of::<TileGrid>() == 27 * size_of::<i32>());

#[derive(Clone, Copy)]
pub(crate) enum TilingKernel {
    Extract,
    Copy,
    Blend,
    FinishStrip,
    Finish,
}

impl TilingKernel {
    fn index(self) -> usize {
        match self {
            Self::Extract => 0,
            Self::Copy => 1,
            Self::Blend => 2,
            Self::FinishStrip => 3,
            Self::Finish => 4,
        }
    }

    fn name(self) -> &'static CStr {
        match self {
            Self::Extract => c"extract_tiles",
            Self::Copy => c"copy_tiles",
            Self::Blend => c"blend_tiles",
            Self::FinishStrip => c"finish_strip",
            Self::Finish => c"finish_page",
        }
    }
}

pub(crate) struct PageMemory {
    pub(crate) arena: Option<DeviceBuffer>,
    pub(crate) host: Option<PinnedBuffer>,
    downloads: Option<Stream>,
    tiling_module: Option<Module>,
    tiling_kernels: [Option<KernelHandle>; 5],
}

impl Default for PageMemory {
    fn default() -> Self {
        Self {
            arena: None,
            host: None,
            downloads: None,
            tiling_module: None,
            tiling_kernels: [None; 5],
        }
    }
}

impl PageMemory {
    fn take_arena(&mut self, device: Device, bytes: usize) -> Result<DeviceBuffer> {
        if let Some(arena) = self.arena.take()
            && arena.capacity() >= bytes
        {
            return Ok(arena);
        }
        DeviceBuffer::new(device, bytes).map_err(InferError::from)
    }

    fn take_host(&mut self, device: Device, bytes: usize) -> Result<PinnedBuffer> {
        if let Some(host) = self.host.take()
            && host.capacity() >= bytes
        {
            return Ok(host);
        }
        PinnedBuffer::new(device, bytes).map_err(InferError::from)
    }

    fn tiling_kernel(&mut self, device: Device, kind: TilingKernel) -> Result<KernelHandle> {
        if let Some(handle) = self.tiling_kernels[kind.index()] {
            return Ok(handle);
        }
        if self.tiling_module.is_none() {
            self.tiling_module = Some(Module::tiling(device).map_err(InferError::from)?);
        }
        let module = self.tiling_module.as_ref().expect("loaded tiling module");
        let handle = module.bind_kernel(kind.name()).map_err(InferError::from)?;
        self.tiling_kernels[kind.index()] = Some(handle);
        Ok(handle)
    }

    fn downloads(&mut self, device: Device) -> Result<&Stream> {
        if self.downloads.is_none() {
            self.downloads = Some(Stream::new(device).map_err(InferError::from)?);
        }
        Ok(self.downloads.as_ref().expect("page download stream"))
    }
}

pub(crate) trait HipTilerSession {
    fn page_device(&self) -> Device;
    fn page_state(&mut self) -> (&Stream, &mut PageMemory);
    fn page_prepared(&self, shape: Shape) -> bool;
    fn page_prepare(&mut self, shape: Shape) -> Result<()>;
    fn page_model_ptrs(&mut self) -> (*mut c_void, *mut c_void);
    fn page_enqueue(&mut self) -> Result<()>;

    fn page_sync(&mut self) -> Result<()> {
        self.page_state().0.synchronize().map_err(InferError::from)
    }

    fn page_download_sync(&mut self) -> Result<()> {
        let (_, memory) = self.page_state();
        if let Some(downloads) = memory.downloads.as_ref() {
            downloads.synchronize().map_err(InferError::from)?;
        }
        Ok(())
    }

    fn page_launch(
        &mut self,
        kind: TilingKernel,
        grid: [u32; 3],
        args: &mut [*mut c_void],
    ) -> Result<()> {
        let device = self.page_device();
        let (stream, memory) = self.page_state();
        let handle = memory.tiling_kernel(device, kind)?;
        let module = memory.tiling_module.as_ref().expect("tiling module");
        // SAFETY: Tiling dispatches match the shared kernel signatures and
        // buffers remain live until the stream drains.
        unsafe { stream.launch_handle(module, handle, grid, [THREADS, 1, 1], args) }
            .map_err(InferError::from)
    }

    fn take_page_arena(&mut self, bytes: usize) -> Result<DeviceBuffer> {
        let device = self.page_device();
        let (_, memory) = self.page_state();
        memory.take_arena(device, bytes)
    }

    fn take_page_host(&mut self, bytes: usize) -> Result<PinnedBuffer> {
        let device = self.page_device();
        let (_, memory) = self.page_state();
        memory.take_host(device, bytes)
    }
}

struct Strip {
    ready: Event,
    bytes: Range<usize>,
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
    let mut strips = Vec::new();
    let outcome = (|| -> Result<()> {
        session.page_prepare(plan.plan.groups[0].shape)?;
        session.page_device().select().map_err(InferError::from)?;

        // SAFETY: All page operations are ordered on the session stream. We
        // drain it even on a partial failure before reading or freeing buffers.
        let enqueued = (|| -> Result<()> {
            unsafe {
                host.write(&page.input[..plan.source_size]);
                session
                    .page_state()
                    .0
                    .upload_at(&mut arena, source, &host, 0, plan.source_size)
                    .map_err(InferError::from)?;
                if plan.sum_size != 0 {
                    session
                        .page_state()
                        .0
                        .zero_at(&mut arena, sums, plan.sum_size)
                        .map_err(InferError::from)?;
                    session
                        .page_state()
                        .0
                        .zero_at(&mut arena, weights, plan.weight_size)
                        .map_err(InferError::from)?;
                }
                if plan.ring_strip {
                    session
                        .page_state()
                        .0
                        .zero_at(&mut arena, result, plan.result_size)
                        .map_err(InferError::from)?;
                }
                {
                    let mut walk = HipPage {
                        session,
                        arena: &arena,
                        host: &mut host,
                        page: arena.at(source),
                        sums: arena.at(sums),
                        weights: arena.at(weights),
                        result: arena.at(result),
                        result_offset: result,
                        pixels: plan.num_pixels,
                        strips: &mut strips,
                    };
                    PageWalk::new(plan).run(&mut walk)?;
                }
                if !plan.ring_strip {
                    session
                        .page_state()
                        .0
                        .download_at(&mut host, 0, &arena, result, plan.result_size)
                        .map_err(InferError::from)?;
                }
                Ok(())
            }
        })();
        let synchronized = session.page_sync();
        let downloaded = session.page_download_sync();
        enqueued?;
        synchronized?;
        downloaded?;
        if plan.ring_strip {
            for Strip { ready, bytes } in strips {
                ready.synchronize().map_err(InferError::from)?;
                // SAFETY: The signalled copy initialized this result strip.
                let source = unsafe { host.as_slice(bytes.start, bytes.len()) };
                page.output[bytes.clone()].copy_from_slice(source);
            }
        } else {
            // SAFETY: The completed device-to-host copy initialized the result prefix.
            unsafe { host.read(&mut page.output[..plan.result_size]) };
        }
        Ok(())
    })();
    let (_, memory) = session.page_state();
    memory.arena = Some(arena);
    memory.host = Some(host);
    outcome
}

fn size_overflow() -> InferError {
    InferError::InvalidArgument("HIP tiling arena size overflow".into())
}

struct HipPage<'s, S: HipTilerSession> {
    session: &'s mut S,
    arena: &'s DeviceBuffer,
    host: &'s mut PinnedBuffer,
    page: *mut c_void,
    sums: *mut c_void,
    weights: *mut c_void,
    result: *mut c_void,
    result_offset: usize,
    pixels: usize,
    strips: &'s mut Vec<Strip>,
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
            TilingKernel::Extract,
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
            TilingKernel::Copy,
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
            TilingKernel::Blend,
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
            TilingKernel::FinishStrip,
            groups((grid.width * grid.scale) as usize, rows as usize),
            *grid,
            self.sums,
            self.weights,
            self.result,
            y_start,
            rows
        )?;
        let out_width = grid.width * grid.scale;
        let row_bytes = out_width as usize * grid.output_channels as usize;
        let start = y_start as usize * row_bytes;
        let bytes = start..start + rows as usize * row_bytes;
        let device = self.session.page_device();
        let finished = Event::new(device, true).map_err(InferError::from)?;
        finished
            .record(self.session.page_state().0)
            .map_err(InferError::from)?;
        let (_, memory) = self.session.page_state();
        let downloads = memory.downloads(device)?;
        finished.wait_in(downloads).map_err(InferError::from)?;
        // SAFETY: `finished` orders this copy after finish_strip; the host
        // destination range is disjoint and reserved until the ready event.
        unsafe {
            downloads
                .download_at(
                    self.host,
                    bytes.start,
                    self.arena,
                    self.result_offset + bytes.start,
                    bytes.len(),
                )
                .map_err(InferError::from)?;
        }
        let ready = Event::new(device, true).map_err(InferError::from)?;
        ready.record(downloads).map_err(InferError::from)?;
        self.strips.push(Strip { ready, bytes });
        Ok(())
    }

    fn finish(&mut self, grid: &TileGrid) -> Result<()> {
        dispatch!(
            self,
            TilingKernel::Finish,
            groups(self.pixels, 1),
            *grid,
            self.sums,
            self.weights,
            self.result
        )
    }
}
