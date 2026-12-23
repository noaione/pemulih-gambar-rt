use std::collections::VecDeque;
use std::ffi::c_void;
use std::ops::Range;

use pemulih_gambar_common::Shape;
use pemulih_gambar_common::tiling::{TileGroup, TilingOptions};
use pemulih_gambar_cuda::kernels::tiling_images;
use pemulih_gambar_cuda::sys::cuda::{CUdeviceptr, CUfunction};
use pemulih_gambar_cuda::{
    CudaError, CudaEvent, CudaModule, CudaStream, DeviceBuffer, PinnedBuffer, PrimaryContext,
    device_used_bytes, launch_kernel, memcpy_d_to_h_async, memcpy_h_to_d_async, memset_d8_async,
    memset_d32_async,
};

use super::PageBuffers;
use crate::error::{InferError, Result, narrow};
use crate::kernel::KernelSession;
use crate::tiling::{BlendRegion, PageWalk, TileGrid, TileOps, plan_page};

/// Rows per block of the `blend_tiles` kernel, its `blend_rows`.
const BLEND_ROWS: i32 = 16;

struct EdgeEntry {
    shape: Shape,
    kernel: Box<dyn KernelSession>,
}

pub struct PageTiler {
    primary: PrimaryContext,
    _module: CudaModule,
    stream: CudaStream,
    /// Downloads finished strips while `stream` renders the next tiles.
    downloads: CudaStream,
    extract: CUfunction,
    copy: CUfunction,
    blend: CUfunction,
    finish: CUfunction,
    finish_strip: CUfunction,
    staging: PinnedBuffer,
    /// Tile input and output for sessions without their own graph buffers,
    /// allocated on first use and freed when the page is done.
    tile_io: DeviceBuffer,
    edges: Vec<EdgeEntry>,
    /// Device memory in use after the last page's allocations (`cuMemGetInfo`).
    page_device_used: u64,
}

impl PageTiler {
    pub fn new(device_id: i32) -> Result<Self> {
        let primary = PrimaryContext::retain(device_id)?;
        let _scope = primary.scope()?;
        let (cubins, ptx) = tiling_images();
        let (module, _) = primary.load_kernel_module(cubins, ptx)?;
        let extract = module.function("extract_tiles")?;
        let copy = module.function("copy_tiles_ring")?;
        let blend = module.function("blend_tiles_ring")?;
        let finish = module.function("finish_page")?;
        let finish_strip = module.function("finish_strip_ring")?;
        let stream = CudaStream::new_non_blocking(primary.context)?;
        let downloads = CudaStream::new_non_blocking(primary.context)?;
        let context = primary.context;
        Ok(Self {
            primary,
            _module: module,
            stream,
            downloads,
            extract,
            copy,
            blend,
            finish,
            finish_strip,
            staging: PinnedBuffer::alloc(0)?,
            tile_io: DeviceBuffer::empty(context),
            edges: Vec::new(),
            page_device_used: 0,
        })
    }

    /// Device memory in use at the last page's peak: measured after its arena,
    /// edge sessions and tile buffers were allocated, which is when it peaks.
    pub fn page_device_used(&self) -> u64 {
        self.page_device_used
    }

    /// Lends out the reusable pinned page buffer, grown to at least `bytes`.
    /// Put it back in `self.staging` once the page is done.
    fn take_staging(&mut self, bytes: usize) -> Result<PinnedBuffer> {
        let staging = std::mem::replace(&mut self.staging, PinnedBuffer::alloc(0)?);
        if bytes <= staging.len() {
            return Ok(staging);
        }
        // Free the smaller buffer before pinning the larger one.
        drop(staging);
        Ok(PinnedBuffer::alloc(bytes)?)
    }

    fn edge_runner<F>(
        &mut self,
        base_kernel: &dyn KernelSession,
        shape: Shape,
        open_edge: &mut F,
    ) -> Result<&mut dyn KernelSession>
    where
        F: FnMut(&dyn KernelSession) -> Result<Box<dyn KernelSession>>,
    {
        if let Some(pos) = self.edges.iter().position(|e| e.shape == shape) {
            let entry = self.edges.remove(pos);
            self.edges.push(entry);
            return Ok(self.newest_edge());
        }

        // Preparing an edge session runs kernels in the activation buffers it shares with the base
        // session, so the batches in flight must finish first.
        self.stream.synchronize()?;
        let mut runner = if self.edges.len() == 3 {
            Some(self.edges.remove(0).kernel)
        } else {
            None
        };

        // On out-of-memory, evict the oldest edge session and retry with the same runner.
        let kernel = loop {
            let mut current = match runner.take() {
                Some(kernel) => kernel,
                None => open_edge(base_kernel)?,
            };
            match current.prepare_shape(shape) {
                Ok(()) => break current,
                Err(err @ InferError::Cuda(CudaError::OutOfMemory { .. }))
                | Err(err @ InferError::OutOfMemory(_)) => {
                    if self.edges.is_empty() {
                        return Err(err);
                    }
                    self.edges.remove(0);
                    runner = Some(current);
                }
                Err(err) => return Err(err),
            }
        };

        self.edges.push(EdgeEntry { shape, kernel });
        Ok(self.newest_edge())
    }

    /// The most recently used edge session, which `edge_runner` always leaves last.
    fn newest_edge(&mut self) -> &mut dyn KernelSession {
        &mut *self
            .edges
            .last_mut()
            .expect("edge_runner pushes an edge session before returning it")
            .kernel
    }
}

impl Drop for PageTiler {
    fn drop(&mut self) {
        if self.primary.scope().is_ok() {
            let _ = self.stream.synchronize();
            let _ = self.downloads.synchronize();
        }
    }
}

fn launch_1d(
    function: CUfunction,
    stream: pemulih_gambar_cuda::sys::cuda::CUstream,
    work: usize,
    params: &mut [*mut c_void],
    tiles: u32,
) -> Result<()> {
    let threads = 256u32;
    let blocks = if work > 0 {
        narrow((1 + (work - 1) / 256).min(65535), "GPU tiling block count")?
    } else {
        1
    };
    launch_kernel(
        function,
        stream,
        (blocks, tiles.min(65535), 1),
        (threads, 1, 1),
        0,
        params,
    )?;
    Ok(())
}

/// Stream and device buffers shared by every batch submitted for one page.
#[derive(Clone, Copy)]
struct PageLaunch {
    stream: pemulih_gambar_cuda::sys::cuda::CUstream,
    page: CUdeviceptr,
    sums: CUdeviceptr,
    weights: CUdeviceptr,
    destination: CUdeviceptr,
    /// Rows in the `destination` ring (0: the whole page).
    ring_rows: i32,
}

/// [`TileOps`] on CUDA: launches each step on the tiler's stream.
struct CudaOps<'a, F> {
    kernel: &'a mut dyn KernelSession,
    tiler: &'a mut PageTiler,
    open_edge: Option<F>,
    launch: PageLaunch,
    /// Input and output tiles of the current group's model.
    tile_input: CUdeviceptr,
    tile_output: CUdeviceptr,
    pixels: usize,
    /// The current group runs on `kernel`, else on the newest edge session.
    base: bool,
    /// Pinned ring, laid out like the `destination` ring, that finished strips are downloaded to.
    host: &'a mut [u8],
    output: &'a mut [u8],
    strips: VecDeque<Strip>,
}

/// Output rows on their way to the pinned ring, which hold once `ready` completes.
struct Strip {
    ready: CudaEvent,
    rows: Range<i32>,
}

/// The ring parts holding page rows `rows`: (first page row, first ring row, row count).
fn ring_parts(rows: Range<i32>, ring_rows: i32) -> impl Iterator<Item = (i32, i32, i32)> {
    let mut y = rows.start;
    std::iter::from_fn(move || {
        if y >= rows.end {
            return None;
        }
        let ring_y = if ring_rows > 0 { y % ring_rows } else { y };
        let count = if ring_rows > 0 {
            (rows.end - y).min(ring_rows - ring_y)
        } else {
            rows.end - y
        };
        let part = (y, ring_y, count);
        y += count;
        Some(part)
    })
}

impl<F> CudaOps<'_, F> {
    fn row_bytes(grid: &TileGrid) -> Result<usize> {
        narrow(
            grid.width * grid.scale * grid.output_channels,
            "GPU tiling row size",
        )
    }

    /// Waits for the oldest strip and moves it from the pinned ring to the page. `clear` also zeroes
    /// its ring rows on `stream` for the rows that wrap onto them.
    fn drain_strip(&mut self, grid: &TileGrid, clear: bool) -> Result<()> {
        let Some(Strip { ready, rows }) = self.strips.pop_front() else {
            return Ok(());
        };
        ready.synchronize()?;
        let row_bytes = Self::row_bytes(grid)?;
        let PageLaunch {
            stream,
            destination,
            ring_rows,
            ..
        } = self.launch;
        for (y, ring_y, count) in ring_parts(rows, ring_rows) {
            let to = narrow::<_, usize>(y, "GPU tiling row")? * row_bytes;
            let from = narrow::<_, usize>(ring_y, "GPU tiling row")? * row_bytes;
            let len = narrow::<_, usize>(count, "GPU tiling row count")? * row_bytes;
            self.output[to..to + len].copy_from_slice(&self.host[from..from + len]);
            if clear {
                // blend_tiles and finish_strip leave uncovered pixels as they find them.
                memset_d8_async(destination + from as u64, 0, len, stream)?;
            }
        }
        Ok(())
    }

    /// Drains every strip still in flight. It queues no more work: once the last strip is ready,
    /// `stream` and `downloads` are done with the arena and the pinned ring.
    fn drain_all(&mut self, grid: &TileGrid) -> Result<()> {
        while !self.strips.is_empty() {
            self.drain_strip(grid, false)?;
        }
        Ok(())
    }
}

impl<F> TileOps for CudaOps<'_, F>
where
    F: FnMut(&dyn KernelSession) -> Result<Box<dyn KernelSession>>,
{
    fn extract(
        &mut self,
        grid: &TileGrid,
        mut first_column: i32,
        mut first_row: i32,
        mut real: i32,
    ) -> Result<()> {
        let PageLaunch {
            stream, mut page, ..
        } = self.launch;
        let mut tile_input = self.tile_input;
        let plane = grid.input_plane()?;
        let batch: u32 = narrow(grid.batch, "GPU tiling batch size")?;
        let mut grid = *grid;
        launch_1d(
            self.tiler.extract,
            stream,
            plane,
            &mut [
                (&mut grid as *mut TileGrid).cast(),
                (&mut page as *mut CUdeviceptr).cast(),
                (&mut tile_input as *mut CUdeviceptr).cast(),
                (&mut first_column as *mut i32).cast(),
                (&mut first_row as *mut i32).cast(),
                (&mut real as *mut i32).cast(),
            ],
            batch,
        )
    }

    fn begin_group(&mut self, base: bool, group: &TileGroup) -> Result<()> {
        self.base = base;
        if !base {
            let open_edge = self
                .open_edge
                .as_mut()
                .expect("a tile plan with several group shapes needs an edge-session opener");
            self.tiler
                .edge_runner(&*self.kernel, group.shape, open_edge)?;
        }
        let model: &mut dyn KernelSession = if base {
            &mut *self.kernel
        } else {
            self.tiler.newest_edge()
        };
        // Tiles go straight into the graph's own buffers when it has them.
        let (input, output) = match model.device_io(group.shape)? {
            Some(io) => io,
            None => {
                let in_bytes: usize = narrow(group.io.input.bytes, "GPU tiling tile size")?;
                let out_bytes: usize = narrow(group.io.output.bytes, "GPU tiling tile size")?;
                let offset = (in_bytes + 255) & !255;
                let bytes = offset + out_bytes;
                let tiler = &mut *self.tiler;
                if tiler.tile_io.len() < bytes {
                    // Wait for the batches still using the old buffer before freeing it.
                    tiler.stream.synchronize()?;
                    let (ctx, dev) = (tiler.primary.context, tiler.primary.device);
                    tiler.tile_io = DeviceBuffer::empty(ctx);
                    let what = "GPU tiling tile buffers";
                    tiler.tile_io = match DeviceBuffer::alloc(ctx, dev, bytes, what) {
                        Ok(buf) => buf,
                        Err(err @ CudaError::OutOfMemory { .. }) => {
                            // Evict the older edge sessions, never the one about to run.
                            let keep = usize::from(!base);
                            if tiler.edges.len() <= keep {
                                return Err(err.into());
                            }
                            let evict = tiler.edges.len() - keep;
                            tiler.edges.drain(..evict);
                            DeviceBuffer::alloc(ctx, dev, bytes, what)?
                        }
                        Err(err) => return Err(err.into()),
                    };
                }
                let base = tiler.tile_io.as_ptr();
                (base, base + offset as u64)
            }
        };
        self.tile_input = input;
        self.tile_output = output;
        let used = device_used_bytes()?;
        self.tiler.page_device_used = self.tiler.page_device_used.max(used);
        Ok(())
    }

    fn model(&mut self, group: &TileGroup) -> Result<()> {
        let model: &mut dyn KernelSession = if self.base {
            &mut *self.kernel
        } else {
            self.tiler.newest_edge()
        };
        model.enqueue_device(
            group.shape,
            self.tile_input,
            self.tile_output,
            self.launch.stream,
        )
    }

    fn copy(
        &mut self,
        grid: &TileGrid,
        mut first_column: i32,
        mut first_row: i32,
        mut real: i32,
    ) -> Result<()> {
        let PageLaunch {
            stream,
            mut destination,
            mut ring_rows,
            ..
        } = self.launch;
        let mut tile_output = self.tile_output;
        let plane = grid.output_plane()?;
        let tiles: u32 = narrow(real, "GPU tiling batch size")?;
        let mut grid = *grid;
        launch_1d(
            self.tiler.copy,
            stream,
            plane,
            &mut [
                (&mut grid as *mut TileGrid).cast(),
                (&mut tile_output as *mut CUdeviceptr).cast(),
                (&mut destination as *mut CUdeviceptr).cast(),
                (&mut first_column as *mut i32).cast(),
                (&mut first_row as *mut i32).cast(),
                (&mut real as *mut i32).cast(),
                (&mut ring_rows as *mut i32).cast(),
            ],
            tiles,
        )
    }

    fn blend(&mut self, grid: &TileGrid, region: BlendRegion) -> Result<()> {
        let PageLaunch {
            stream,
            mut sums,
            mut weights,
            mut destination,
            mut ring_rows,
            ..
        } = self.launch;
        let mut tile_output = self.tile_output;
        let BlendRegion {
            mut first,
            mut real,
            mut left,
            mut top,
            width: mut region_width,
            height: mut region_height,
        } = region;
        let bx = narrow(1 + (region_width - 1) / 256, "GPU tiling blend width")?;
        let by = narrow(
            1 + (region_height - 1) / BLEND_ROWS,
            "GPU tiling blend height",
        )?;
        let mut grid = *grid;
        launch_kernel(
            self.tiler.blend,
            stream,
            (bx, by, 1),
            (256, 1, 1),
            0,
            &mut [
                (&mut grid as *mut TileGrid).cast(),
                (&mut tile_output as *mut CUdeviceptr).cast(),
                (&mut sums as *mut CUdeviceptr).cast(),
                (&mut weights as *mut CUdeviceptr).cast(),
                (&mut destination as *mut CUdeviceptr).cast(),
                (&mut first as *mut u64).cast(),
                (&mut real as *mut i32).cast(),
                (&mut left as *mut i32).cast(),
                (&mut top as *mut i32).cast(),
                (&mut region_width as *mut i32).cast(),
                (&mut region_height as *mut i32).cast(),
                (&mut ring_rows as *mut i32).cast(),
            ],
        )?;
        Ok(())
    }

    fn finish_strip(&mut self, grid: &TileGrid, mut y_start: i32, mut rows: i32) -> Result<()> {
        let PageLaunch {
            stream,
            mut sums,
            mut weights,
            mut destination,
            mut ring_rows,
            ..
        } = self.launch;
        let page_rows = y_start..y_start + rows;
        if ring_rows > 0 && rows > grid.strip_height {
            return Err(InferError::InvalidArgument(format!(
                "GPU tiling flush of {rows} rows exceeds the {}-row strip",
                grid.strip_height
            )));
        }
        // Without overlap the tiles were copied in final form.
        if grid.overlap != 0 {
            let out_width = grid.width * grid.scale;
            let bx = narrow(
                (1 + (out_width - 1) / 256).min(65535),
                "GPU tiling output width",
            )?;
            let by = narrow(rows.min(65535), "GPU tiling row count")?;
            let mut grid = *grid;
            launch_kernel(
                self.tiler.finish_strip,
                stream,
                (bx, by, 1),
                (256, 1, 1),
                0,
                &mut [
                    (&mut grid as *mut TileGrid).cast(),
                    (&mut sums as *mut CUdeviceptr).cast(),
                    (&mut weights as *mut CUdeviceptr).cast(),
                    (&mut destination as *mut CUdeviceptr).cast(),
                    (&mut y_start as *mut i32).cast(),
                    (&mut rows as *mut i32).cast(),
                    (&mut ring_rows as *mut i32).cast(),
                ],
            )?;
        }

        let row_bytes = Self::row_bytes(grid)?;
        let downloads = self.tiler.downloads.raw();
        let context = self.tiler.primary.context;
        let finished = CudaEvent::new(context, true)?;
        finished.record(stream)?;
        finished.wait_in(downloads)?;
        for (_, ring_y, count) in ring_parts(page_rows.clone(), ring_rows) {
            let start = narrow::<_, usize>(ring_y, "GPU tiling row")? * row_bytes;
            let len = narrow::<_, usize>(count, "GPU tiling row count")? * row_bytes;
            memcpy_d_to_h_async(
                &mut self.host[start..start + len],
                destination + start as u64,
                downloads,
            )
            .map_err(|e| e.with_operation("Download result strip"))?;
        }
        let ready = CudaEvent::new(context, true)?;
        ready.record(downloads)?;
        self.strips.push_back(Strip {
            ready,
            rows: page_rows.clone(),
        });

        // Later batches write rows below `page_rows.end + strip_height`; a 2-strip ring wraps
        // those onto strips that started more than a strip before `page_rows.end`.
        // After the page's last rows nothing writes the ring again; drain_all takes the rest.
        let out_height = grid.height * grid.scale;
        if ring_rows > 0 && page_rows.end < out_height {
            // Rows are only written again if the ring wraps.
            let clear = grid.overlap != 0 && ring_rows < out_height;
            while self
                .strips
                .front()
                .is_some_and(|strip| strip.rows.start < page_rows.end - grid.strip_height)
            {
                self.drain_strip(grid, clear)?;
            }
        }
        Ok(())
    }

    fn finish(&mut self, grid: &TileGrid) -> Result<()> {
        let PageLaunch {
            stream,
            mut sums,
            mut weights,
            mut destination,
            ..
        } = self.launch;
        let mut grid = *grid;
        launch_1d(
            self.tiler.finish,
            stream,
            self.pixels,
            &mut [
                (&mut grid as *mut TileGrid).cast(),
                (&mut sums as *mut CUdeviceptr).cast(),
                (&mut weights as *mut CUdeviceptr).cast(),
                (&mut destination as *mut CUdeviceptr).cast(),
            ],
            1,
        )
    }
}

pub fn run_tiled<F>(
    kernel: &mut dyn KernelSession,
    tiler_slot: &mut Option<PageTiler>,
    device_id: i32,
    page_buffers: PageBuffers<'_>,
    options: TilingOptions,
    open_edge: Option<F>,
) -> Result<()>
where
    F: FnMut(&dyn KernelSession) -> Result<Box<dyn KernelSession>>,
{
    let PageBuffers {
        height,
        width,
        input,
        output,
    } = page_buffers;
    let mut page = plan_page(
        &*kernel,
        height,
        width,
        input.len(),
        output.len(),
        options,
        open_edge.is_some(),
    )?;
    page.strip_copies()?;
    // 8-bit pages keep two strips of output rows on the device and in pinned memory: finished
    // rows download while later ones are written.
    let ring_rows = if page.ring_strip {
        page.out_height
            .min(page.grid.strip_height.saturating_mul(2))
    } else {
        0
    };
    let result_bytes = if ring_rows > 0 {
        let row_bytes =
            page.result_size / narrow::<_, usize>(page.out_height, "GPU tiling output height")?;
        row_bytes * narrow::<_, usize>(ring_rows, "GPU tiling ring rows")?
    } else {
        page.result_size
    };

    let tiler = match tiler_slot {
        Some(tiler) => tiler,
        None => tiler_slot.insert(PageTiler::new(device_id)?),
    };
    let _scope = tiler.primary.scope()?;

    match kernel.prepare_shape(page.plan.groups[0].shape) {
        Ok(()) => {}
        Err(err @ InferError::Cuda(CudaError::OutOfMemory { .. }))
        | Err(err @ InferError::OutOfMemory(_)) => {
            if tiler.edges.is_empty() {
                return Err(err);
            }
            tiler.edges.clear();
            kernel.prepare_shape(page.plan.groups[0].shape)?;
        }
        Err(err) => return Err(err),
    }

    let host_size = page.source_size.max(result_bytes);
    let mut arena_bytes = 0usize;
    let mut reserve = |bytes: usize| -> Result<usize> {
        let alignment = 256usize;
        let remaining = usize::MAX - arena_bytes;
        if bytes > remaining - (alignment - 1) {
            return Err(InferError::InvalidArgument(
                "GPU tiling arena size overflow".into(),
            ));
        }
        let offset = arena_bytes;
        arena_bytes += (bytes + alignment - 1) & !(alignment - 1);
        Ok(offset)
    };
    let page_offset = reserve(page.source_size)?;
    let sums_offset = reserve(page.sum_size)?;
    let weights_offset = reserve(page.weight_size)?;
    let result_offset = if page.reuse_sums {
        sums_offset
    } else {
        reserve(result_bytes)?
    };

    let ctx = tiler.primary.context;
    let dev = tiler.primary.device;
    let arena = match DeviceBuffer::alloc(ctx, dev, arena_bytes, "GPU tiling arena") {
        Ok(buf) => buf,
        Err(err @ CudaError::OutOfMemory { .. }) => {
            if tiler.edges.is_empty() {
                return Err(err.into());
            }
            tiler.edges.clear();
            DeviceBuffer::alloc(ctx, dev, arena_bytes, "GPU tiling arena")?
        }
        Err(err) => return Err(err.into()),
    };
    let base = arena.as_ptr();
    tiler.page_device_used = device_used_bytes()?;

    let mut host = if page.raw {
        PinnedBuffer::alloc(host_size)?
    } else {
        tiler.take_staging(host_size)?
    };
    host.as_mut_slice()[..page.source_size].copy_from_slice(&input[..page.source_size]);

    let launch = PageLaunch {
        stream: tiler.stream.raw(),
        page: base + page_offset as u64,
        sums: base + sums_offset as u64,
        weights: base + weights_offset as u64,
        destination: base + result_offset as u64,
        ring_rows,
    };
    let run_page = || -> Result<()> {
        memcpy_h_to_d_async(
            launch.page,
            &host.as_slice()[..page.source_size],
            launch.stream,
        )
        .map_err(|e| e.with_operation("Upload input page"))?;
        if page.grid.overlap != 0 {
            memset_d32_async(launch.sums, 0, page.accum_values, launch.stream)?;
            memset_d32_async(launch.weights, 0, page.accum_pixels, launch.stream)?;
        }
        if page.ring_strip && page.grid.overlap != 0 {
            // Neither blending nor finish_strip writes uncovered pixels.
            memset_d8_async(launch.destination, 0, result_bytes, launch.stream)?;
        }
        let ring = page.ring_strip;
        let mut ops = CudaOps {
            kernel,
            tiler: &mut *tiler,
            open_edge,
            launch,
            tile_input: 0,
            tile_output: 0,
            pixels: page.num_pixels,
            base: true,
            host: if ring {
                &mut host.as_mut_slice()[..result_bytes]
            } else {
                &mut []
            },
            output: if ring {
                &mut output[..page.result_size]
            } else {
                &mut []
            },
            strips: VecDeque::new(),
        };
        PageWalk::new(&page).run(&mut ops)?;
        if ring {
            return ops.drain_all(&page.grid);
        }
        memcpy_d_to_h_async(
            &mut host.as_mut_slice()[..page.result_size],
            launch.destination,
            launch.stream,
        )
        .map_err(|e| e.with_operation("Download result page"))?;
        tiler.stream.synchronize()?;
        output[..page.result_size].copy_from_slice(&host.as_slice()[..page.result_size]);
        Ok(())
    };
    let run = run_page();

    if run.is_err() || !tiler.tile_io.is_empty() {
        // Copies may still be in flight; wait before `host` is reused or freed.
        let _ = tiler.stream.synchronize();
        let _ = tiler.downloads.synchronize();
        tiler.tile_io = DeviceBuffer::empty(ctx);
    }
    if !page.raw {
        tiler.staging = host;
    }
    run
}

#[cfg(test)]
mod tests {
    use super::ring_parts;

    #[test]
    fn ring_parts_split_at_the_wrap() {
        let parts = |start, end, ring| ring_parts(start..end, ring).collect::<Vec<_>>();
        assert_eq!(parts(5, 12, 8), [(5, 5, 3), (8, 0, 4)]);
        assert_eq!(parts(16, 20, 8), [(16, 0, 4)]);
        assert_eq!(parts(3, 9, 0), [(3, 3, 6)]);
        assert!(parts(4, 4, 8).is_empty());
    }
}
