use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Parser, Subcommand, ValueEnum};
use half::f16;
use pemulih_gambar_common::model::Dtype;
use pemulih_gambar_common::{OverlapMethod, Shape, TileLayout, TilingOptions};
use pemulih_gambar_rt::{
    Backend, CacheStatus, InferenceSession, Precision, SessionOptions, available_providers,
    get_providers, preload_dll_libraries,
};

#[derive(Parser)]
#[command(name = "pemulih-gambar-cli", about = "pemulih-gambar inference CLI")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Inspect an .ummodel package without initializing CUDA
    Read { model: PathBuf },
    /// Show which inference backends are compiled and currently available
    Backends {
        /// Directory containing backend runtime DLLs; repeat for separate library locations
        #[arg(long = "dll-dir", value_name = "DIR")]
        dll_dirs: Vec<PathBuf>,
    },
    /// Convert a .safetensors, .pth, .pt or .ckpt checkpoint into an .ummodel package
    Export {
        checkpoint: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        /// Fail unless the detected family matches
        #[arg(long)]
        kernel: Option<String>,
    },
    /// Run and benchmark image inference on a PNG
    Run {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
        /// Inference passes to discard before timing
        #[arg(long, default_value_t = 2)]
        warmup: u32,
        /// Number of timed inference passes
        #[arg(long, default_value_t = 5)]
        runs: u32,
        /// Precision to test; repeat to test several precisions
        #[arg(long, value_enum, default_value = "mixed", action = clap::ArgAction::Append)]
        precision: Vec<PrecisionArg>,
        /// Backend to test; repeat to test several backends
        #[arg(long, value_enum, default_value = default_backend_arg(), action = clap::ArgAction::Append)]
        backend: Vec<BackendArg>,
        /// Enable GPU page tiling with this tile edge in source pixels
        #[arg(long, value_name = "PIXELS")]
        tile_size: Option<u32>,
        /// Maximum tiles per GPU batch; requires --tile-size
        #[arg(long, value_name = "COUNT")]
        batch_size: Option<u32>,
        /// Shared tile edge in source pixels; requires --tile-size
        #[arg(long, value_name = "PIXELS")]
        overlap: Option<u32>,
        /// Tile layout: fixed, variable, even, or fewest-even
        #[arg(long, value_enum, requires = "tile_size")]
        tiling: Option<TilingMethodArg>,
        /// How overlapping tiles are blended
        #[arg(long, value_enum, requires = "tile_size")]
        overlap_method: Option<OverlapMethodArg>,
        #[arg(long, default_value_t = 0)]
        device: i32,
        /// Directory containing CUDA DLLs; repeat when libraries live in separate locations
        #[arg(long = "dll-dir", value_name = "DIR")]
        dll_dirs: Vec<PathBuf>,
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        #[arg(long)]
        direct: bool,
        /// Integer kernel option NAME=VALUE or BACKEND:NAME=VALUE; repeat to set multiple
        #[arg(
            long = "kernel-option",
            visible_alias = "option",
            value_name = "NAME=VALUE"
        )]
        options: Vec<String>,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum PrecisionArg {
    Mixed,
    Fp16,
    Fp32,
}

#[derive(Clone, Copy, ValueEnum)]
enum BackendArg {
    Cuda,
    Vulkan,
    Hip,
    Metal,
    Auto,
}

#[derive(Clone, Copy, ValueEnum)]
enum TilingMethodArg {
    #[value(name = "fixed")]
    Fixed,
    #[value(name = "variable")]
    Variable,
    #[value(name = "even")]
    Even,
    #[value(name = "fewest-even")]
    FewestEven,
}

impl TilingMethodArg {
    fn layout(self) -> (TileLayout, bool) {
        match self {
            Self::Fixed => (TileLayout::Default, false),
            Self::Variable => (TileLayout::Default, true),
            Self::Even => (TileLayout::Even, false),
            Self::FewestEven => (TileLayout::FewestEven, false),
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum OverlapMethodArg {
    #[value(name = "centered")]
    Centered,
    #[value(name = "linear")]
    Linear,
}

impl From<OverlapMethodArg> for OverlapMethod {
    fn from(value: OverlapMethodArg) -> Self {
        match value {
            OverlapMethodArg::Centered => Self::Centered,
            OverlapMethodArg::Linear => Self::Linear,
        }
    }
}

fn default_backend_arg() -> &'static str {
    match Backend::default() {
        Backend::Cuda => "cuda",
        _ => "auto",
    }
}

impl From<BackendArg> for Backend {
    fn from(value: BackendArg) -> Self {
        match value {
            BackendArg::Cuda => Self::Cuda,
            BackendArg::Vulkan => Self::Vulkan,
            BackendArg::Hip => Self::Hip,
            BackendArg::Metal => Self::Metal,
            BackendArg::Auto => Self::Auto,
        }
    }
}

impl From<PrecisionArg> for Precision {
    fn from(value: PrecisionArg) -> Self {
        match value {
            PrecisionArg::Mixed => Self::Mixed,
            PrecisionArg::Fp16 => Self::Fp16,
            PrecisionArg::Fp32 => Self::Fp32,
        }
    }
}

fn read_png(path: &Path) -> Result<(u32, u32, Vec<u8>), Box<dyn std::error::Error>> {
    let decoder = png::Decoder::new(BufReader::new(File::open(path)?));
    let mut decoder = decoder;
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info()?;
    let (width, height) = (reader.info().width, reader.info().height);
    let pixels = usize::try_from(width)?
        .checked_mul(usize::try_from(height)?)
        .ok_or("PNG dimensions are too large")?;
    let buffer_size = reader
        .output_buffer_size()
        .ok_or("PNG output buffer size overflow")?;
    if buffer_size
        > pixels
            .checked_mul(4)
            .ok_or("PNG dimensions are too large")?
    {
        return Err("PNG output buffer exceeds its dimensions".into());
    }
    let mut decoded = vec![0; buffer_size];
    let frame = reader.next_frame(&mut decoded)?;
    let decoded = &decoded[..frame.buffer_size()];
    if frame.width != width || frame.height != height {
        return Err("Animated PNG input is not supported".into());
    }
    let channels = match frame.color_type {
        png::ColorType::Grayscale => 1,
        png::ColorType::GrayscaleAlpha => 2,
        png::ColorType::Rgb => 3,
        png::ColorType::Rgba => 4,
        png::ColorType::Indexed => return Err("PNG palette was not expanded".into()),
    };
    let expected_bytes = pixels
        .checked_mul(channels)
        .ok_or("PNG dimensions are too large")?;
    let rgb_bytes = pixels
        .checked_mul(3)
        .ok_or("PNG dimensions are too large")?;
    if frame.bit_depth != png::BitDepth::Eight || decoded.len() != expected_bytes {
        return Err("PNG decoder returned an unsupported pixel layout".into());
    }

    let mut rgb = Vec::with_capacity(rgb_bytes);
    match frame.color_type {
        png::ColorType::Grayscale => {
            for &gray in decoded {
                rgb.extend_from_slice(&[gray, gray, gray]);
            }
        }
        png::ColorType::GrayscaleAlpha => {
            for pixel in decoded.as_chunks::<2>().0 {
                rgb.extend_from_slice(&[pixel[0], pixel[0], pixel[0]]);
            }
        }
        png::ColorType::Rgb => rgb.extend_from_slice(decoded),
        png::ColorType::Rgba => {
            for pixel in decoded.as_chunks::<4>().0 {
                rgb.extend_from_slice(&pixel[..3]);
            }
        }
        png::ColorType::Indexed => unreachable!("palette layout was rejected above"),
    }
    Ok((frame.width, frame.height, rgb))
}

fn rgb_to_tensor(rgb: &[u8], dtype: Dtype) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let capacity = (rgb.len() / 3)
        .checked_mul(3 * dtype.element_bytes())
        .ok_or("PNG dimensions are too large")?;
    let mut tensor = Vec::new();
    tensor.try_reserve_exact(capacity)?;
    for channel in 0..3 {
        for pixel in rgb.as_chunks::<3>().0 {
            let value = f32::from(pixel[channel]) / 255.0;
            match dtype {
                Dtype::Float16 => {
                    tensor.extend_from_slice(&f16::from_f32(value).to_bits().to_le_bytes())
                }
                Dtype::Float32 => tensor.extend_from_slice(&value.to_le_bytes()),
            }
        }
    }
    Ok(tensor)
}

fn tensor_sample(bytes: &[u8], index: usize, dtype: Dtype) -> f32 {
    match dtype {
        Dtype::Float16 => {
            let offset = index * 2;
            f16::from_bits(u16::from_le_bytes([bytes[offset], bytes[offset + 1]])).to_f32()
        }
        Dtype::Float32 => {
            let offset = index * 4;
            f32::from_le_bytes(
                bytes[offset..offset + 4]
                    .try_into()
                    .expect("sample is four bytes"),
            )
        }
    }
}

fn tensor_to_rgb(
    bytes: &[u8],
    shape: Shape,
    dtype: Dtype,
) -> Result<(u32, u32, Vec<u8>), Box<dyn std::error::Error>> {
    let [batch, channels, height, width] = shape.dimensions;
    if shape.rank != 4 || batch != 1 || channels != 3 {
        return Err("PNG output requires a single 3-channel NCHW tensor".into());
    }
    let pixels = usize::try_from(height)?
        .checked_mul(usize::try_from(width)?)
        .ok_or("Model output dimensions are too large")?;
    let expected = pixels
        .checked_mul(3 * dtype.element_bytes())
        .ok_or("Model output dimensions are too large")?;
    if bytes.len() != expected {
        return Err(format!(
            "Model output has {} bytes; expected {expected}",
            bytes.len()
        )
        .into());
    }
    let mut rgb = vec![0; pixels * 3];
    for pixel in 0..pixels {
        for channel in 0..3 {
            let value = tensor_sample(bytes, channel * pixels + pixel, dtype).clamp(0.0, 1.0);
            rgb[pixel * 3 + channel] = (value * 255.0).round() as u8;
        }
    }
    Ok((width, height, rgb))
}

fn write_png(
    path: &Path,
    width: u32,
    height: u32,
    rgb: &[u8],
) -> Result<(), Box<dyn std::error::Error>> {
    let file = BufWriter::new(File::create(path)?);
    let mut encoder = png::Encoder::new(file, width, height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.write_header()?.write_image_data(rgb)?;
    Ok(())
}

fn paint(text: impl std::fmt::Display, color: &str, enabled: bool) -> String {
    if enabled {
        format!("\x1b[{color}m{text}\x1b[0m")
    } else {
        text.to_string()
    }
}

#[derive(Clone, Copy)]
struct BenchSummary {
    requested_backend: Backend,
    backend: Backend,
    precision: Precision,
    mean_ms: f64,
    median_ms: f64,
    min_ms: f64,
    max_ms: f64,
    output_width: u32,
    output_height: u32,
}

fn backend_name(backend: Backend) -> &'static str {
    match backend {
        Backend::Cuda => "CUDA",
        Backend::Vulkan => "Vulkan",
        Backend::Hip => "HIP",
        Backend::Metal => "Metal",
        Backend::Auto => "Auto",
    }
}

fn precision_name(precision: Precision) -> &'static str {
    match precision {
        Precision::Mixed => "Mixed",
        Precision::Fp16 => "FP16",
        Precision::Fp32 => "FP32",
    }
}

fn tiling_method_name(options: TilingOptions, variable: bool) -> &'static str {
    if variable {
        "variable"
    } else {
        match options.layout {
            TileLayout::Default => "fixed",
            TileLayout::Even => "even",
            TileLayout::FewestEven => "fewest-even",
        }
    }
}

fn overlap_method_name(method: OverlapMethod) -> &'static str {
    match method {
        OverlapMethod::Centered => "centered",
        OverlapMethod::Linear => "linear",
    }
}

fn benchmark_name(summary: &BenchSummary) -> String {
    if summary.requested_backend == summary.backend {
        format!(
            "{} / {}",
            backend_name(summary.backend),
            precision_name(summary.precision)
        )
    } else {
        format!(
            "{} → {} / {}",
            backend_name(summary.requested_backend),
            backend_name(summary.backend),
            precision_name(summary.precision)
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn benchmark_configuration(
    model: &Path,
    output: &Path,
    pixels: &[u8],
    shape: Shape,
    width: u32,
    height: u32,
    tiling_options: Option<TilingOptions>,
    variable_tiling: bool,
    warmup: u32,
    runs: u32,
    requested_backend: Backend,
    precision: Precision,
    device: i32,
    dll_dirs: &[PathBuf],
    cache_dir: Option<&Path>,
    direct: bool,
    shared_kernel_options: &BTreeMap<String, i64>,
    backend_kernel_options: &BTreeMap<String, BTreeMap<String, i64>>,
    color: bool,
) -> Result<BenchSummary, Box<dyn std::error::Error>> {
    let requested_label = format!(
        "{} / {}",
        backend_name(requested_backend),
        precision_name(precision)
    );
    println!(
        "\n  {} · opening session",
        paint(&requested_label, "1;36", color)
    );
    std::io::stdout().flush()?;
    if requested_backend == Backend::Auto && !backend_kernel_options.is_empty() {
        return Err(
            "Backend-scoped kernel options require an explicit --backend (cuda, vulkan, hip, or metal)"
                .into(),
        );
    }
    let mut kernel_options = shared_kernel_options.clone();
    let backend_key = match requested_backend {
        Backend::Cuda => Some("cuda"),
        Backend::Vulkan => Some("vulkan"),
        Backend::Hip => Some("hip"),
        Backend::Metal => Some("metal"),
        Backend::Auto => None,
    };
    if let Some(scoped) = backend_key.and_then(|key| backend_kernel_options.get(key)) {
        kernel_options.extend(scoped.clone());
    }
    let mut session = InferenceSession::open(
        model,
        SessionOptions {
            device_id: device,
            backend: requested_backend,
            precision,
            enable_cuda_graph: !direct,
            dll_dirs: dll_dirs.to_vec(),
            cache_dir: cache_dir.map(Path::to_path_buf),
            kernel_options,
        },
    )?;
    let backend = session.backend();
    let model_info = session.model_info();
    let (input_tensor, mut out_bytes, direct_output, tiled_output) =
        if let Some(options) = tiling_options {
            let output_width = width
                .checked_mul(model_info.scale)
                .ok_or("Tiled output width overflow")?;
            let output_height = height
                .checked_mul(model_info.scale)
                .ok_or("Tiled output height overflow")?;
            let output_bytes = usize::try_from(output_width)?
                .checked_mul(usize::try_from(output_height)?)
                .and_then(|pixels| pixels.checked_mul(3))
                .ok_or("Tiled output image is too large")?;
            println!(
                "  Preparing   GPU tiles · {} · {} px · batch {} · overlap {} px ({})",
                tiling_method_name(options, variable_tiling),
                options.tile_size,
                options.batch_size,
                options.overlap,
                overlap_method_name(options.overlap_method)
            );
            std::io::stdout().flush()?;
            (
                Vec::new(),
                vec![0u8; output_bytes],
                None,
                Some((output_width, output_height)),
            )
        } else {
            let io = session.describe(shape)?;
            let input_tensor = rgb_to_tensor(pixels, io.input.dtype)?;
            if input_tensor.len() as u64 != io.input.bytes {
                return Err(format!(
                    "Input tensor has {} bytes; expected {}",
                    input_tensor.len(),
                    io.input.bytes
                )
                .into());
            }
            println!(
                "  Preparing   {} × {} shape; first use may tune kernel plans",
                width, height
            );
            std::io::stdout().flush()?;
            session.prepare(shape)?;
            (
                input_tensor,
                vec![0u8; usize::try_from(io.output.bytes)?],
                Some((io.output.shape, io.output.dtype)),
                None,
            )
        };
    let label = if requested_backend == backend {
        format!("{} / {}", backend_name(backend), precision_name(precision))
    } else {
        format!(
            "{} → {} / {}",
            backend_name(requested_backend),
            backend_name(backend),
            precision_name(precision)
        )
    };
    println!("  Session     {}", paint(&label, "1;36", color));
    println!(
        "  Engine      {}  ·  device {}",
        model_info.kernel,
        session.device_id()
    );
    if let Some(options) = tiling_options {
        println!(
            "  Tiling      {} · tile {} px · batch {} · overlap {} px · {} blending",
            tiling_method_name(options, variable_tiling),
            options.tile_size,
            options.batch_size,
            options.overlap,
            overlap_method_name(options.overlap_method)
        );
    }

    for index in 0..warmup {
        let started = Instant::now();
        if let Some(options) = tiling_options {
            session.run_tiled(
                height,
                width,
                options,
                pixels,
                &mut out_bytes,
                variable_tiling,
            )?;
        } else {
            session.run(shape, &input_tensor, &mut out_bytes)?;
        }
        println!(
            "  Warm-up {:02} · {:>9.3} ms",
            index + 1,
            started.elapsed().as_secs_f64() * 1000.0
        );
    }

    let mut run_times = Vec::with_capacity(usize::try_from(runs)?);
    for index in 0..runs {
        let started = Instant::now();
        if let Some(options) = tiling_options {
            session.run_tiled(
                height,
                width,
                options,
                pixels,
                &mut out_bytes,
                variable_tiling,
            )?;
        } else {
            session.run(shape, &input_tensor, &mut out_bytes)?;
        }
        let elapsed = started.elapsed().as_secs_f64() * 1000.0;
        run_times.push(elapsed);
        let megapixels_per_second = f64::from(width) * f64::from(height) / (elapsed * 1000.0);
        println!(
            "  {} · Run {:02} · {:>9.3} ms · {:>8.2} MPx/s",
            paint(&label, "36", color),
            index + 1,
            elapsed,
            megapixels_per_second
        );
    }

    let (output_width, output_height, output_rgb) = if let Some((width, height)) = tiled_output {
        (width, height, out_bytes)
    } else {
        let (shape, dtype) = direct_output.expect("direct inference has an output tensor");
        tensor_to_rgb(&out_bytes, shape, dtype)?
    };
    write_png(output, output_width, output_height, &output_rgb)?;
    let setup = session.session_info();
    let cache_color = match setup.cache_status {
        CacheStatus::Hit => "32;1",
        CacheStatus::Miss | CacheStatus::Rebuilt => "33;1",
        CacheStatus::Unavailable => "31;1",
        CacheStatus::Disabled => "2",
    };
    println!(
        "  Cache       {}{}",
        paint(format!("{:?}", setup.cache_status), cache_color, color),
        cache_dir.map_or(String::new(), |path| format!("  ·  {}", path.display()))
    );
    println!(
        "  Setup       load {:.2} ms  ·  plan tuning {:.2} ms  ·  shape total {:.2} ms",
        setup.model_load_ms,
        setup.shape_setup_ms[1],
        setup.shape_setup_ms.iter().sum::<f64>()
    );
    if !session.cache_message().is_empty() {
        println!("  Cache note  {}", session.cache_message());
    }

    let mean_ms = run_times.iter().sum::<f64>() / f64::from(runs);
    let mut sorted_times = run_times;
    sorted_times.sort_by(f64::total_cmp);
    let middle = sorted_times.len() / 2;
    let median_ms = if sorted_times.len() % 2 == 0 {
        (sorted_times[middle - 1] + sorted_times[middle]) / 2.0
    } else {
        sorted_times[middle]
    };
    let summary = BenchSummary {
        requested_backend,
        backend,
        precision,
        mean_ms,
        median_ms,
        min_ms: sorted_times[0],
        max_ms: sorted_times[sorted_times.len() - 1],
        output_width,
        output_height,
    };
    print!("  Releasing   {} session...", paint(&label, "36", color));
    std::io::stdout().flush()?;
    drop(session);
    println!(" done");
    Ok(summary)
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    match cli.command {
        Command::Read { model } => {
            let pkg = pemulih_gambar_common::ModelPackage::open(&model)?;
            println!(
                "family={} ({}) schema={} sections={}",
                pkg.family.name(),
                pkg.raw_family,
                pkg.schema,
                pkg.sections().count()
            );
        }
        Command::Backends { dll_dirs } => {
            let dll_paths: Vec<&Path> = dll_dirs.iter().map(PathBuf::as_path).collect();
            let _preload_results = preload_dll_libraries(&dll_paths)?;
            let compiled = get_providers();
            let available = available_providers();
            let color = std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none();
            println!("\n  {}", paint("pemulih-gambar · backends", "1;36", color));
            println!(
                "  {}",
                paint("──────────────────────────────────────", "2", color)
            );
            println!(
                "  {}  {}  {}",
                paint(format!("{:<9}", "Backend"), "1;37", color),
                paint(format!("{:<10}", "Compiled"), "1;37", color),
                paint("Available", "1;37", color)
            );
            for (name, backend) in [
                ("CUDA", Backend::Cuda),
                ("HIP", Backend::Hip),
                ("Metal", Backend::Metal),
                ("Vulkan", Backend::Vulkan),
            ] {
                let is_compiled = compiled.contains(&backend);
                let is_available = available.contains(&backend);
                let compiled_text = if is_compiled { "yes" } else { "no" };
                let available_text = if !is_compiled {
                    "—"
                } else if is_available {
                    "yes"
                } else {
                    "no"
                };
                println!(
                    "  {}  {}  {}",
                    paint(format!("{name:<9}"), "1;37", color),
                    paint(
                        format!("{compiled_text:<10}"),
                        if is_compiled { "32" } else { "2" },
                        color
                    ),
                    paint(
                        available_text,
                        if is_available {
                            "32;1"
                        } else if is_compiled {
                            "33"
                        } else {
                            "2"
                        },
                        color
                    )
                );
            }
            println!(
                "\n  {}",
                paint(
                    "Available means a runtime and usable device were found; model-specific libraries may still be needed.",
                    "2",
                    color
                )
            );
        }
        Command::Export {
            checkpoint,
            output,
            kernel,
        } => {
            pemulih_gambar_export::export_model(&checkpoint, &output, kernel.as_deref())?;
            println!("Wrote {}", output.display());
        }
        Command::Run {
            model,
            input,
            output,
            warmup,
            runs,
            precision,
            backend,
            tile_size,
            batch_size,
            overlap,
            tiling,
            overlap_method,
            device,
            dll_dirs,
            cache_dir,
            direct,
            options,
        } => {
            let mut shared_kernel_options = BTreeMap::new();
            let mut backend_kernel_options = BTreeMap::<String, BTreeMap<String, i64>>::new();
            for entry in options {
                let (scope, assignment) = if let Some((backend, assignment)) = entry.split_once(':')
                {
                    let backend = backend.to_ascii_lowercase();
                    if !matches!(backend.as_str(), "cuda" | "vulkan" | "hip" | "metal") {
                        return Err(format!(
                            "Unknown kernel-option backend '{backend}'; use cuda, vulkan, hip, or metal"
                        )
                        .into());
                    }
                    (Some(backend), assignment)
                } else {
                    (None, entry.as_str())
                };
                let (name, val) = assignment
                    .split_once('=')
                    .filter(|(k, v)| !k.is_empty() && !v.is_empty())
                    .ok_or_else(|| format!("Kernel options must use name=value format: {entry}"))?;
                let target = match scope {
                    Some(backend) => backend_kernel_options.entry(backend).or_default(),
                    None => &mut shared_kernel_options,
                };
                target.insert(name.to_string(), val.parse()?);
            }

            if runs == 0 {
                return Err("--runs must be at least 1".into());
            }
            let (tiling_options, variable_tiling) = match tile_size {
                Some(tile_size) => {
                    let (layout, variable) = tiling.unwrap_or(TilingMethodArg::Fixed).layout();
                    let options = TilingOptions {
                        tile_size,
                        batch_size: batch_size.unwrap_or(1),
                        overlap: overlap.unwrap_or(0),
                        overlap_method: overlap_method.unwrap_or(OverlapMethodArg::Centered).into(),
                        layout,
                        ..Default::default()
                    };
                    if options.tile_size == 0 || options.batch_size == 0 {
                        return Err("--tile-size and --batch-size must be at least 1".into());
                    }
                    (Some(options), variable)
                }
                None if batch_size.is_some()
                    || overlap.is_some()
                    || tiling.is_some()
                    || overlap_method.is_some() =>
                {
                    return Err(
                        "--batch-size, --overlap, --tiling, and --overlap-method require --tile-size"
                            .into(),
                    );
                }
                None => (None, false),
            };
            let (width, height, pixels) = read_png(&input)?;
            let shape = Shape::nchw(1, 3, height, width);
            let color = std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none();
            let backends = backend.into_iter().map(Backend::from).collect::<Vec<_>>();
            let precisions = precision
                .into_iter()
                .map(Precision::from)
                .collect::<Vec<_>>();
            let configuration_count = backends.len() * precisions.len();

            println!(
                "\n  {}",
                paint("pemulih-gambar · inference bench", "1;36", color)
            );
            println!("  Model       {}", model.display());
            println!(
                "  Image       {} × {}  ·  {}",
                width,
                height,
                input.display()
            );
            println!(
                "  Matrix      {} backend(s) × {} precision(s) = {} configurations",
                backends.len(),
                precisions.len(),
                configuration_count
            );
            println!("  Sampling    {warmup} warm-up + {runs} timed run(s) per configuration");
            let mut summaries = Vec::with_capacity(configuration_count);
            let mut failures = 0;
            for requested_backend in backends {
                for &requested_precision in &precisions {
                    match benchmark_configuration(
                        &model,
                        &output,
                        &pixels,
                        shape,
                        width,
                        height,
                        tiling_options,
                        variable_tiling,
                        warmup,
                        runs,
                        requested_backend,
                        requested_precision,
                        device,
                        &dll_dirs,
                        cache_dir.as_deref(),
                        direct,
                        &shared_kernel_options,
                        &backend_kernel_options,
                        color,
                    ) {
                        Ok(summary) => summaries.push(summary),
                        Err(error) => {
                            failures += 1;
                            println!(
                                "\n  {} {} / {}: {error}",
                                paint("FAILED", "1;31", color),
                                backend_name(requested_backend),
                                precision_name(requested_precision)
                            );
                        }
                    }
                }
            }

            if summaries.is_empty() {
                return Err("All requested backend/precision configurations failed".into());
            }

            println!("\n  {}", paint("Benchmark summary", "1;37", color));
            for summary in &summaries {
                let megapixels_per_second =
                    f64::from(width) * f64::from(height) / (summary.mean_ms * 1000.0);
                println!(
                    "  {:<25} mean {:>8.3} ms · median {:>8.3} ms · {:>8.2} MPx/s · range {:.3}–{:.3} ms",
                    benchmark_name(summary),
                    summary.mean_ms,
                    summary.median_ms,
                    megapixels_per_second,
                    summary.min_ms,
                    summary.max_ms
                );
            }
            let fastest = summaries
                .iter()
                .min_by(|left, right| left.median_ms.total_cmp(&right.median_ms))
                .expect("at least one configuration succeeded");
            let slowest = summaries
                .iter()
                .max_by(|left, right| left.median_ms.total_cmp(&right.median_ms))
                .expect("at least one configuration succeeded");
            println!(
                "\n  {} {} · {:.3} ms median",
                paint("Fastest", "1;32", color),
                benchmark_name(fastest),
                fastest.median_ms
            );
            println!(
                "  {} {} · {:.3} ms median",
                paint("Slowest", "1;31", color),
                benchmark_name(slowest),
                slowest.median_ms
            );
            let last = summaries
                .last()
                .expect("at least one configuration succeeded");
            println!(
                "  Output      {} × {}  ·  {}  ·  from {}",
                last.output_width,
                last.output_height,
                paint(output.display(), "32", color),
                benchmark_name(last)
            );
            if failures > 0 {
                println!(
                    "  {} {} configuration(s) failed",
                    paint("Note", "33", color),
                    failures
                );
            }
        }
    }
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("{err}");
        std::process::exit(1);
    }
}
