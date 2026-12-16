use std::path::PathBuf;

use clap::{Parser, Subcommand, ValueEnum};
use pemulih_gambar_rt::{Backend, InferenceSession, Precision, SessionOptions, Shape};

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
    /// Convert a .safetensors, .pth, .pt or .ckpt checkpoint into an .ummodel package
    Export {
        checkpoint: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        /// Fail unless the detected family matches
        #[arg(long)]
        kernel: Option<String>,
    },
    /// Run synchronous tensor inference on raw binary input
    Run {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        batch: u32,
        #[arg(long)]
        height: u32,
        #[arg(long)]
        width: u32,
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value = "mixed")]
        precision: PrecisionArg,
        #[arg(long, default_value = "cuda")]
        backend: BackendArg,
        #[arg(long, default_value_t = 0)]
        device: i32,
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        #[arg(long)]
        direct: bool,
        #[arg(long = "option", value_name = "NAME=VALUE")]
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
    Auto,
}

impl From<BackendArg> for Backend {
    fn from(value: BackendArg) -> Self {
        match value {
            BackendArg::Cuda => Self::Cuda,
            BackendArg::Vulkan => Self::Vulkan,
            BackendArg::Hip => Self::Hip,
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
            batch,
            height,
            width,
            input,
            output,
            precision,
            backend,
            device,
            cache_dir,
            direct,
            options,
        } => {
            let mut opts = SessionOptions {
                device_id: device,
                backend: backend.into(),
                precision: precision.into(),
                enable_cuda_graph: !direct,
                cache_dir,
                ..Default::default()
            };
            for entry in options {
                let (name, val) = entry
                    .split_once('=')
                    .filter(|(k, v)| !k.is_empty() && !v.is_empty())
                    .ok_or_else(|| format!("Kernel options must use name=value format: {entry}"))?;
                opts.kernel_options.insert(name.to_string(), val.parse()?);
            }

            let mut session = InferenceSession::open(&model, opts)?;
            let shape = Shape::nchw(batch, 3, height, width);
            let io = session.describe(shape)?;
            let input_bytes = std::fs::read(&input)?;
            if input_bytes.len() as u64 != io.input.bytes {
                return Err(format!(
                    "Raw input must contain exactly {} bytes (got {})",
                    io.input.bytes,
                    input_bytes.len()
                )
                .into());
            }
            let mut out_bytes = vec![0u8; io.output.bytes as usize];
            session.run(shape, &input_bytes, &mut out_bytes)?;
            std::fs::write(&output, &out_bytes)?;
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
