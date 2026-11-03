// wavelet — Wavelet à trous bandpass filter for fluorescence microscopy images.
// Rust port of Wavelet_filter_func.m (DeriveryLab / Fabrice Cordelières 2008).
// Copyright 2026 Emmanuel Derivery @DeriveryLab

const BANNER: &str = concat!("Welcome to Deriverylab RUST Wavelet_Filter  v", "1.03");

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::sync::Arc;

use anyhow::{anyhow, Context, Result};
use clap::Parser;
use cudarc::driver::{CudaDevice, CudaFunction, CudaSlice, LaunchAsync, LaunchConfig};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use rayon::prelude::*;
use tiff::decoder::ifd::Value;
use tiff::decoder::{Decoder, DecodingResult};
use tiff::tags::Tag;

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

#[derive(Parser, Debug)]
#[command(
    about = "Wavelet à trous bandpass filter for fluorescence microscopy images.\n\
             Applies a multi-scale Gaussian-difference (à trous) filter to every frame\n\
             of a TIFF stack and writes a Fiji/ImageJ-compatible output TIFF.\n\
             Pass a directory as --input to process all TIFFs in that folder (batch mode).\n\
             Equivalent to the MATLAB Wavelet_filter_func (DeriveryLab).\n\
             Copyright 2026 Emmanuel Derivery @DeriveryLab"
)]
struct Args {
    /// Input TIFF file, or directory containing TIFF files (batch mode)
    #[arg(long)]
    input: String,

    /// Output TIFF file (single-file mode) or output directory (batch mode).
    /// Optional: defaults to {stem}_wavelet.tif next to the input in file mode,
    /// or the same directory as --input in batch mode.
    #[arg(long)]
    output: Option<String>,

    /// First wavelet scale to include (1 = finest detail, 1-indexed)
    #[arg(long, default_value_t = 1)]
    k1: usize,

    /// Last wavelet scale to include (must be >= k1)
    #[arg(long, default_value_t = 8)]
    k2: usize,

    /// Average the filtered image with the original: output = (filtered + original) / 2
    #[arg(long)]
    average: bool,

    /// Number of channels — read from input ImageJ metadata when omitted.
    /// Specify to override a missing or wrong value.
    #[arg(long = "nC")]
    nc: Option<usize>,

    /// Number of Z slices — read from input ImageJ metadata when omitted.
    /// Specify to override a missing or wrong value.
    #[arg(long = "nZ")]
    nz: Option<usize>,

    /// Number of timepoints — read from input ImageJ metadata when omitted.
    /// Specify to override a missing or wrong value.
    #[arg(long = "nT")]
    nt: Option<usize>,

    /// Save output as 32-bit float instead of the default 16-bit unsigned integer.
    #[arg(long = "f32", default_value_t = false, action = clap::ArgAction::SetTrue)]
    save_f32: bool,

    /// Write in Fiji/ImageJ large-file format (single IFD, pages contiguous).
    /// Pass --fiji-mode=false to write standard BigTIFF instead.
    #[arg(long = "fiji-mode", default_value_t = true, action = clap::ArgAction::Set)]
    fiji_mode: bool,

    /// Number of threads for parallel frame processing (0 = all available CPUs).
    /// Ignored when --gpu is active.
    #[arg(long, default_value_t = 0)]
    threads: usize,

    /// Use GPU (CUDA) for convolutions instead of CPU
    #[arg(long)]
    gpu: bool,

    /// GPU device index (0-based); auto-selects least-busy if the chosen GPU is > 50% utilised
    #[arg(long = "gpu-id", default_value_t = 0)]
    gpu_id: u32,

    /// CUDA threads per block (GPU mode only)
    #[arg(long, default_value_t = 256)]
    tpb: u32,
}

struct WriteOpts {
    save_u16:  bool,
    fiji_mode: bool,
}

// ---------------------------------------------------------------------------
// GPU context — device + compiled kernels, created once per run
// ---------------------------------------------------------------------------

struct GpuContext {
    device:   Arc<CudaDevice>,
    f_conv_h: CudaFunction,
    f_conv_v: CudaFunction,
    f_diff:   CudaFunction,
    f_avg:    CudaFunction,
    f_clamp:  CudaFunction,
    tpb:      u32,
}

impl GpuContext {
    fn new(gpu_id: u32, tpb: u32) -> Result<Self> {
        let device = CudaDevice::new(gpu_id as usize)
            .with_context(|| format!("Failed to initialise CUDA device {gpu_id}"))?;
        let (cc_major, cc_minor) = compute_capability(&device);
        println!("Compiling GPU kernels for compute_{cc_major}{cc_minor}");
        let arch: &'static str = format!("compute_{cc_major}{cc_minor}").leak();
        let ptx = compile_ptx_with_opts(
            cuda_src(),
            CompileOptions { arch: Some(arch), ..Default::default() },
        ).context("CUDA kernel compilation failed")?;
        device.load_ptx(ptx, "wavelet",
            &["conv_h", "conv_v", "difference", "average_input", "clamp_u16"])?;
        let f_conv_h = device.get_func("wavelet", "conv_h")
            .ok_or_else(|| anyhow!("conv_h not found"))?;
        let f_conv_v = device.get_func("wavelet", "conv_v")
            .ok_or_else(|| anyhow!("conv_v not found"))?;
        let f_diff   = device.get_func("wavelet", "difference")
            .ok_or_else(|| anyhow!("difference not found"))?;
        let f_avg    = device.get_func("wavelet", "average_input")
            .ok_or_else(|| anyhow!("average_input not found"))?;
        let f_clamp  = device.get_func("wavelet", "clamp_u16")
            .ok_or_else(|| anyhow!("clamp_u16 not found"))?;
        Ok(GpuContext { device, f_conv_h, f_conv_v, f_diff, f_avg, f_clamp, tpb })
    }
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------
// Sleep prevention (Windows) — keeps the machine awake for long batch runs.
// RAII guard so every early return / `?` error still restores normal sleep
// behaviour when it drops.
// ---------------------------------------------------------------------------

/// Opt this process out of Windows power throttling (EcoQoS). On hybrid
/// Intel CPUs (P- and E-cores) Windows otherwise runs a process it considers
/// to be in the background -- launched from a console not in focus, by the
/// job submitter or Processing_suiteR -- on the efficiency cores: measured
/// 1.9x slower (2026-09-26). This changes only where threads are scheduled,
/// never what they compute. Resolved at run time, so the binary still starts
/// on Windows versions without the API (the call is then skipped).
#[cfg(windows)]
fn disable_power_throttling() {
    #[repr(C)]
    struct PowerThrottlingState {
        version: u32,
        control_mask: u32,
        state_mask: u32,
    }
    extern "system" {
        fn GetModuleHandleA(name: *const u8) -> isize;
        fn GetProcAddress(module: isize, name: *const u8) -> *const std::ffi::c_void;
        fn GetCurrentProcess() -> isize;
    }
    type SetProcessInformationFn = unsafe extern "system" fn(isize, i32, *const std::ffi::c_void, u32) -> i32;
    unsafe {
        let kernel32 = GetModuleHandleA(b"kernel32.dll\0".as_ptr());
        if kernel32 == 0 {
            return;
        }
        let f = GetProcAddress(kernel32, b"SetProcessInformation\0".as_ptr());
        if f.is_null() {
            return;
        }
        let f: SetProcessInformationFn = std::mem::transmute(f);
        // ProcessPowerThrottling = 4; ControlMask EXECUTION_SPEED (1) with
        // StateMask 0 = never throttle.
        let state = PowerThrottlingState { version: 1, control_mask: 1, state_mask: 0 };
        f(
            GetCurrentProcess(),
            4,
            &state as *const PowerThrottlingState as *const std::ffi::c_void,
            std::mem::size_of::<PowerThrottlingState>() as u32,
        );
    }
}

#[cfg(windows)]
struct SleepGuard;

#[cfg(windows)]
impl SleepGuard {
    fn new() -> Self {
        #[cfg(windows)]
        disable_power_throttling();
        use windows::Win32::System::Power::{
            SetThreadExecutionState, ES_AWAYMODE_REQUIRED, ES_CONTINUOUS, ES_SYSTEM_REQUIRED,
        };
        unsafe {
            SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED);
        }
        SleepGuard
    }
}

#[cfg(windows)]
impl Drop for SleepGuard {
    fn drop(&mut self) {
        use windows::Win32::System::Power::{SetThreadExecutionState, ES_CONTINUOUS};
        unsafe {
            SetThreadExecutionState(ES_CONTINUOUS);
        }
    }
}

#[cfg(not(windows))]
struct SleepGuard;

#[cfg(not(windows))]
impl SleepGuard {
    fn new() -> Self {
        SleepGuard
    }
}

// ---------------------------------------------------------------------------

fn main() -> Result<()> {
    let _sleep_guard = SleepGuard::new();

    let args = Args::parse();

    println!("{BANNER}");
    println!("Input    : {}", args.input);
    println!("k1={} k2={} average={}", args.k1, args.k2, args.average);

    if args.k1 < 1 {
        anyhow::bail!("--k1 must be >= 1 (got {})", args.k1);
    }
    if args.k1 > args.k2 {
        anyhow::bail!("--k1 must be <= --k2 (got k1={} k2={})", args.k1, args.k2);
    }

    let available = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let threads = if args.threads == 0 { available } else { args.threads.min(available) };
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
        .ok();
    println!("Threads  : {threads}");

    let opts = WriteOpts { save_u16: !args.save_f32, fiji_mode: args.fiji_mode };

    // Precompute 1D Gaussian kernels for scales j = 1 ..= k2+1 (shared across all files).
    let kernels: Vec<Vec<f32>> = (1..=(args.k2 + 1))
        .map(|j| make_gaussian_1d(j as f32, 10 * j))
        .collect();

    let input_path = std::path::Path::new(&args.input);

    if input_path.is_dir() {
        // -----------------------------------------------------------------------
        // Batch / folder mode
        // -----------------------------------------------------------------------
        println!("Mode     : batch (folder)");

        let out_dir = match &args.output {
            Some(p) => {
                let od = std::path::Path::new(p);
                fs::create_dir_all(od)
                    .with_context(|| format!("Cannot create output directory: {p}"))?;
                od.to_path_buf()
            }
            None => input_path.to_path_buf(),
        };

        // Collect TIFFs, skip files whose stem ends with _wavelet to avoid
        // reprocessing outputs from a previous run.
        let mut tiff_files: Vec<std::path::PathBuf> = fs::read_dir(&args.input)
            .with_context(|| format!("Cannot read directory: {}", args.input))?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| {
                let ext = p.extension()
                    .map(|e| e.to_string_lossy().to_lowercase())
                    .unwrap_or_default();
                if ext == "tif" || ext == "tiff" {
                    let stem = p.file_stem().unwrap_or_default().to_string_lossy();
                    !stem.ends_with("_wavelet")
                } else {
                    false
                }
            })
            .collect();
        tiff_files.sort();

        if tiff_files.is_empty() {
            println!("No TIFF files found in {}", args.input);
            return Ok(());
        }
        println!("Files    : {}", tiff_files.len());

        // GPU context created once — PTX compilation happens here, not per file.
        let gpu_ctx = if args.gpu {
            let gpu_id = select_gpu(args.gpu_id);
            Some(GpuContext::new(gpu_id, args.tpb)?)
        } else {
            None
        };

        // Explicit --output dir → keep original filename (pipeline expects unchanged names).
        // In-place (no --output) → append _wavelet to avoid reprocessing outputs on re-run.
        let explicit_outdir = args.output.is_some();
        for (i, in_path) in tiff_files.iter().enumerate() {
            let stem    = in_path.file_stem().unwrap_or_default().to_string_lossy();
            let out_name = if explicit_outdir { format!("{stem}.tif") } else { format!("{stem}_wavelet.tif") };
            let out_path = out_dir.join(out_name);
            println!("\n[{}/{}] {}", i + 1, tiff_files.len(), in_path.display());
            process_single_file(
                in_path.to_string_lossy().as_ref(),
                out_path.to_string_lossy().as_ref(),
                &args,
                &kernels,
                &opts,
                gpu_ctx.as_ref(),
            )?;
        }
    } else {
        // -----------------------------------------------------------------------
        // Single-file mode
        // -----------------------------------------------------------------------
        let output = match &args.output {
            Some(p) => p.clone(),
            None => {
                let stem   = input_path.file_stem().unwrap_or_default().to_string_lossy();
                let parent = input_path.parent().unwrap_or(std::path::Path::new("."));
                parent.join(format!("{stem}_wavelet.tif"))
                    .to_string_lossy()
                    .into_owned()
            }
        };
        println!("Output   : {output}");
        println!("Mode     : single file");

        let gpu_ctx = if args.gpu {
            let gpu_id = select_gpu(args.gpu_id);
            Some(GpuContext::new(gpu_id, args.tpb)?)
        } else {
            None
        };

        process_single_file(
            &args.input,
            &output,
            &args,
            &kernels,
            &opts,
            gpu_ctx.as_ref(),
        )?;
    }

    println!("\nDone.");
    println!("Copyright 2026 Emmanuel Derivery @DeriveryLab");
    Ok(())
}

// ---------------------------------------------------------------------------
// Single-file processing pipeline (shared by file mode and batch mode)
// ---------------------------------------------------------------------------

fn process_single_file(
    input:   &str,
    output:  &str,
    args:    &Args,
    kernels: &[Vec<f32>],
    opts:    &WriteOpts,
    gpu_ctx: Option<&GpuContext>,
) -> Result<()> {
    let meta = read_tiff_meta(input)?;
    let (pages, width, height) = read_tiff_pages(input)?;
    let n_frames = pages.len();
    println!("  Frames : {n_frames}  ({width} x {height})");

    let w = width  as usize;
    let h = height as usize;

    let output_pages: Vec<Vec<f32>> = if let Some(ctx) = gpu_ctx {
        filter_frames_gpu(ctx, &pages, width, height, kernels, args.k1, args.k2, args.average)?
    } else {
        pages
            .par_iter()
            .map(|frame| filter_frame(frame, w, h, kernels, args.k1, args.k2, args.average))
            .collect()
    };

    // Resolve nc/nz/nt: user override > input metadata > fallback
    let nc_meta = parse_ij_key(&meta.raw_desc, "channels=").unwrap_or(1);
    let nz_meta = parse_ij_key(&meta.raw_desc, "slices=").unwrap_or(1);
    let nc = args.nc.unwrap_or(nc_meta);
    let nz = args.nz.unwrap_or(nz_meta);
    let nt = args.nt.unwrap_or_else(|| {
        let d = nc * nz;
        if d == 0 { n_frames } else { n_frames / d }
    });

    let display_ranges: Vec<(f64, f64)> = (0..nc)
        .map(|c| {
            let max = output_pages
                .iter()
                .skip(c)
                .step_by(nc)
                .flat_map(|p| p.iter().copied())
                .fold(0.0f32, f32::max);
            (0.0f64, max as f64)
        })
        .collect();

    let global_max = display_ranges.iter().map(|r| r.1).fold(0.0f64, f64::max) as f32;
    let ij_desc = ij_desc_minimal(nc, nz, nt, global_max);

    write_tiff_imagej(output, &output_pages, width, height, &ij_desc, &meta, opts, &display_ranges)?;
    println!("  -> {output}");

    Ok(())
}

// ---------------------------------------------------------------------------
// Wavelet à trous algorithm
// ---------------------------------------------------------------------------

/// Abramowitz & Stegun polynomial approximation for erf (max error 1.5e-7).
fn erf_f32(x: f32) -> f32 {
    const P: f32 = 0.3275911;
    const A: [f32; 5] = [0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429];
    let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
    let x = x.abs();
    let t = 1.0 / (1.0 + P * x);
    let poly = t * (A[0] + t * (A[1] + t * (A[2] + t * (A[3] + t * A[4]))));
    sign * (1.0 - poly * (-x * x).exp())
}

/// Normalized 1D Gaussian kernel using erf-integrated pixel model (matches finitegausspsf.m).
/// Each coefficient = erf((x+0.5)/(sqrt(2)*sigma)) - erf((x-0.5)/(sqrt(2)*sigma)).
/// Kernel length = 2*radius + 1.
fn make_gaussian_1d(sigma: f32, radius: usize) -> Vec<f32> {
    let size = 2 * radius + 1;
    let sqrt2_sigma = (2.0f32).sqrt() * sigma;
    let mut k: Vec<f32> = (0..size)
        .map(|i| {
            let x = i as f32 - radius as f32;
            erf_f32((x + 0.5) / sqrt2_sigma) - erf_f32((x - 0.5) / sqrt2_sigma)
        })
        .collect();
    let sum: f32 = k.iter().sum();
    k.iter_mut().for_each(|v| *v /= sum);
    k
}

/// Index into a periodic signal of length `n` at offset `i - r` (any sign,
/// any magnitude): the kernel radius can exceed the image size (radius 10*j
/// reaches 90 px at the default k2=8), where the signal wraps more than once
/// -- as MATLAB's imfilter(..., 'circular') does.
#[inline]
fn wrap_index(i: usize, r: usize, n: usize) -> usize {
    (i as isize - r as isize).rem_euclid(n as isize) as usize
}

/// Horizontal 1D convolution with circular (periodic) boundary conditions.
/// Uses a pre-padded row buffer to avoid per-pixel modulo operations.
fn conv1d_h(src: &[f32], w: usize, h: usize, k: &[f32]) -> Vec<f32> {
    let r = k.len() / 2;
    let mut dst = vec![0.0f32; w * h];
    let mut ext = vec![0.0f32; w + 2 * r];
    for row in 0..h {
        let row_src = &src[row * w..(row + 1) * w];
        // Periodic extension. (Copying the last/first r pixels of the row
        // assumed r <= w and panicked on narrower images.)
        for (i, e) in ext.iter_mut().enumerate() {
            *e = row_src[wrap_index(i, r, w)];
        }
        let row_dst = &mut dst[row * w..(row + 1) * w];
        for x in 0..w {
            let mut acc = 0.0f32;
            for (ki, &kv) in k.iter().enumerate() {
                acc += ext[x + ki] * kv;
            }
            row_dst[x] = acc;
        }
    }
    dst
}

/// Vertical 1D convolution with circular (periodic) boundary conditions.
/// Uses a pre-padded column buffer for sequential memory access in the inner loop.
fn conv1d_v(src: &[f32], w: usize, h: usize, k: &[f32]) -> Vec<f32> {
    let r = k.len() / 2;
    let mut dst = vec![0.0f32; w * h];
    let mut ext = vec![0.0f32; h + 2 * r];
    for x in 0..w {
        // Periodic extension, valid for any r (see conv1d_h).
        for (i, e) in ext.iter_mut().enumerate() {
            *e = src[wrap_index(i, r, h) * w + x];
        }
        for y in 0..h {
            let mut acc = 0.0f32;
            for (ki, &kv) in k.iter().enumerate() {
                acc += ext[y + ki] * kv;
            }
            dst[y * w + x] = acc;
        }
    }
    dst
}

/// Separable 2D Gaussian convolution with circular boundary conditions.
fn gauss2d(frame: &[f32], w: usize, h: usize, kernel: &[f32]) -> Vec<f32> {
    conv1d_v(&conv1d_h(frame, w, h, kernel), w, h, kernel)
}

/// Apply the wavelet à trous bandpass filter to one frame.
/// The sum of the signed bands W_j = C_j - C_{j+1}, j = k1..k2, telescopes to
/// C_k1 - C_{k2+1} (every C_j is a blur of the original frame), so only those
/// two blurs are computed: 4.5x less work than all k2-k1+2 of them at the
/// default k1=1, k2=8. Same result up to float32 rounding (v1.02 summed the
/// bands; validated 2026-11-03). Clamped to [0, 65535] only at the end, as the
/// MATLAB GPU path does.
fn filter_frame(
    frame:   &[f32],
    w:       usize,
    h:       usize,
    kernels: &[Vec<f32>],
    k1:      usize,
    k2:      usize,
    average: bool,
) -> Vec<f32> {
    let npix = w * h;

    let c_lo = gauss2d(frame, w, h, &kernels[k1 - 1]);
    let c_hi = gauss2d(frame, w, h, &kernels[k2]);
    let mut out: Vec<f32> = (0..npix).map(|i| c_lo[i] - c_hi[i]).collect();

    if average {
        for i in 0..npix {
            out[i] = (out[i] + frame[i]) * 0.5;
        }
    }

    for v in &mut out { *v = v.clamp(0.0, 65535.0); }
    out
}

// ---------------------------------------------------------------------------
// GPU implementation (CUDA via cudarc + nvrtc)
// ---------------------------------------------------------------------------

fn cuda_src() -> &'static str {
    r#"
extern "C" __global__
void conv_h(const float* __restrict__ src, float* __restrict__ dst,
            int W, int H, const float* __restrict__ kern, int radius) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y;
    if (x >= W || y >= H) return;
    float acc = 0.0f;
    int klen = 2 * radius + 1;
    int row  = y * W;
    int xb   = x - radius;
    for (int k = 0; k < klen; k++) {
        int xi = xb + k;
        // while, not if: the radius can exceed W (small images), where a
        // single wrap left xi out of bounds -- reads outside the frame.
        while (xi < 0)  xi += W;
        while (xi >= W) xi -= W;
        acc += __ldg(&src[row + xi]) * __ldg(&kern[k]);
    }
    dst[row + x] = acc;
}

extern "C" __global__
void conv_v(const float* __restrict__ src, float* __restrict__ dst,
            int W, int H, const float* __restrict__ kern, int radius) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y;
    if (x >= W || y >= H) return;
    float acc = 0.0f;
    int klen = 2 * radius + 1;
    int yb   = y - radius;
    for (int k = 0; k < klen; k++) {
        int yi = yb + k;
        while (yi < 0)  yi += H;
        while (yi >= H) yi -= H;
        acc += __ldg(&src[yi * W + x]) * __ldg(&kern[k]);
    }
    dst[y * W + x] = acc;
}

extern "C" __global__
void difference(float* __restrict__ out,
                const float* __restrict__ a,
                const float* __restrict__ b, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    out[i] = a[i] - b[i];
}

extern "C" __global__
void average_input(float* __restrict__ out,
                   const float* __restrict__ inp, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    out[i] = (out[i] + inp[i]) * 0.5f;
}

extern "C" __global__
void clamp_u16(float* __restrict__ data, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float v = data[i];
    if      (v < 0.0f)     data[i] = 0.0f;
    else if (v > 65535.0f) data[i] = 65535.0f;
}
"#
}

/// Query the compute capability of an already-initialised device via the CUDA
/// driver API directly, rather than NVML: NVML's own cuda_compute_capability()
/// query has been observed to fail on at least one lab SLURM node for a GTX
/// TITAN X, silently falling back to the old default of (7, 0) here — newer
/// than the TITAN X's real (5, 2), so the kernel got NVRTC-compiled for an
/// architecture the card can't run (CUDA_ERROR_INVALID_PTX). The driver-level
/// attribute query doesn't depend on NVML at all, only on the CudaDevice
/// already having initialised successfully (which it has, by the time this is
/// called). Falls back to (5, 2) — Maxwell, the oldest GPU in the lab — only
/// if that query itself somehow fails; guessing too low is always safe
/// (PTX/JIT is forward-compatible), unlike guessing too high.
fn compute_capability(device: &CudaDevice) -> (u32, u32) {
    use cudarc::driver::sys::CUdevice_attribute;
    let major = device.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR);
    let minor = device.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR);
    match (major, minor) {
        (Ok(maj), Ok(min)) => (maj as u32, min as u32),
        _ => (5, 2),
    }
}

fn select_gpu(requested: u32) -> u32 {
    let Ok(nvml) = nvml_wrapper::Nvml::init() else { return requested };
    let count = nvml.device_count().unwrap_or(1) as u32;
    let gpu_id = if requested >= count {
        println!("GPU {requested} not found ({count} GPU(s) detected), using GPU 0");
        0
    } else {
        requested
    };
    let util = nvml.device_by_index(gpu_id).ok()
        .and_then(|d| d.utilization_rates().ok())
        .map(|u| u.gpu).unwrap_or(0);
    if util > 50 {
        println!("GPU {gpu_id} is {util}% utilised; searching for least-busy GPU...");
        let best = (0..count)
            .filter_map(|i| {
                let u = nvml.device_by_index(i).ok()?.utilization_rates().ok()?.gpu;
                Some((i, u))
            })
            .min_by_key(|&(_, u)| u)
            .map(|(i, _)| i)
            .unwrap_or(0);
        println!("Using GPU {best}");
        best
    } else {
        gpu_id
    }
}

/// Filter all frames on the GPU.
/// Takes a pre-built GpuContext so PTX compilation is not repeated across files
/// in batch mode.  Device buffers are allocated here (per call) because frame
/// dimensions may differ between files.
fn filter_frames_gpu(
    ctx:     &GpuContext,
    pages:   &[Vec<f32>],
    width:   u32,
    height:  u32,
    kernels: &[Vec<f32>],
    k1:      usize,
    k2:      usize,
    average: bool,
) -> Result<Vec<Vec<f32>>> {
    let n_frames = pages.len();
    let npix     = (width * height) as usize;
    let w        = width  as i32;
    let h        = height as i32;
    let tpb      = ctx.tpb;

    // Only scales k1 and k2+1 are needed: the band sum telescopes to
    // C_k1 - C_{k2+1} (see filter_frame).
    let d_k_lo = ctx.device.htod_sync_copy(&kernels[k1 - 1])?;
    let d_k_hi = ctx.device.htod_sync_copy(&kernels[k2])?;
    let r_lo = (10 * k1) as i32;
    let r_hi = (10 * (k2 + 1)) as i32;

    // Pre-allocate working buffers (reused every frame)
    let mut d_input: CudaSlice<f32> = ctx.device.alloc_zeros(npix)?;
    let mut d_temp:  CudaSlice<f32> = ctx.device.alloc_zeros(npix)?;
    let mut d_lo:    CudaSlice<f32> = ctx.device.alloc_zeros(npix)?;
    let mut d_hi:    CudaSlice<f32> = ctx.device.alloc_zeros(npix)?;
    let mut d_out:   CudaSlice<f32> = ctx.device.alloc_zeros(npix)?;

    let bx2d = (width  + tpb - 1) / tpb;
    let cfg2d = LaunchConfig { grid_dim: (bx2d, height, 1), block_dim: (tpb, 1, 1), shared_mem_bytes: 0 };
    let bx1d = (npix as u32 + tpb - 1) / tpb;
    let cfg1d = LaunchConfig { grid_dim: (bx1d, 1, 1), block_dim: (tpb, 1, 1), shared_mem_bytes: 0 };

    let mut output_pages = Vec::with_capacity(n_frames);

    for (fi, frame) in pages.iter().enumerate() {
        ctx.device.htod_sync_copy_into(frame, &mut d_input)?;

        unsafe {
            ctx.f_conv_h.clone().launch(cfg2d, (&d_input, &mut d_temp, w, h, &d_k_lo, r_lo))?;
            ctx.f_conv_v.clone().launch(cfg2d, (&d_temp,  &mut d_lo,   w, h, &d_k_lo, r_lo))?;
            ctx.f_conv_h.clone().launch(cfg2d, (&d_input, &mut d_temp, w, h, &d_k_hi, r_hi))?;
            ctx.f_conv_v.clone().launch(cfg2d, (&d_temp,  &mut d_hi,   w, h, &d_k_hi, r_hi))?;
            ctx.f_diff.clone().launch(cfg1d, (&mut d_out, &d_lo, &d_hi, npix as i32))?;
        }

        if average {
            unsafe { ctx.f_avg.clone().launch(cfg1d, (&mut d_out, &d_input, npix as i32))?; }
        }
        unsafe { ctx.f_clamp.clone().launch(cfg1d, (&mut d_out, npix as i32))?; }

        ctx.device.synchronize().context("CUDA synchronize failed")?;
        output_pages.push(ctx.device.dtoh_sync_copy(&d_out)?);

        if n_frames > 1 {
            print!("\r  frame {}/{}", fi + 1, n_frames);
            let _ = std::io::stdout().flush();
        }
    }
    if n_frames > 1 { println!(); }

    Ok(output_pages)
}

// ---------------------------------------------------------------------------
// TIFF I/O
// (identical conventions to RUST_fiji_format / RUST_metamorph_extraction)
// ---------------------------------------------------------------------------

struct TiffMeta {
    xres:     (u32, u32),
    yres:     (u32, u32),
    res_unit: u16,
    raw_desc: String,
}

fn read_tiff_meta(path: &str) -> Result<TiffMeta> {
    let file = BufReader::new(
        File::open(path).with_context(|| format!("Cannot open TIFF: {path}"))?,
    );
    let mut dec = Decoder::new(file).context("TIFF decoder init failed")?;
    let rational = |v: Value| -> (u32, u32) {
        match v {
            Value::Rational(n, d) => (n, d),
            Value::List(vals) => vals.into_iter()
                .find_map(|x| if let Value::Rational(n, d) = x { Some((n, d)) } else { None })
                .unwrap_or((1, 1)),
            _ => (1, 1),
        }
    };
    let xres     = dec.get_tag(Tag::XResolution).ok().map(rational).unwrap_or((1, 1));
    let yres     = dec.get_tag(Tag::YResolution).ok().map(rational).unwrap_or((1, 1));
    let res_unit = match dec.get_tag(Tag::ResolutionUnit).ok() {
        Some(Value::Short(u))    => u,
        Some(Value::Unsigned(u)) => u as u16,
        _ => 1,
    };
    let raw_desc = match dec.get_tag(Tag::ImageDescription).ok() {
        Some(Value::Ascii(s)) => s,
        _ => String::new(),
    };
    Ok(TiffMeta { xres, yres, res_unit, raw_desc })
}

/// Parse a single integer key from an ImageJ ImageDescription string.
fn parse_ij_key(desc: &str, key: &str) -> Option<usize> {
    desc.lines()
        .find_map(|l| l.strip_prefix(key).and_then(|v| v.trim().parse().ok()))
}

/// Read every page of a TIFF as f32.  Returns (pages, width, height).
fn read_tiff_pages(path: &str) -> Result<(Vec<Vec<f32>>, u32, u32)> {
    let little_endian = {
        let mut magic = [0u8; 2];
        File::open(path)
            .with_context(|| format!("Cannot open TIFF: {path}"))?
            .read_exact(&mut magic)?;
        magic == *b"II"
    };

    let file = BufReader::new(
        File::open(path).with_context(|| format!("Cannot open TIFF: {path}"))?,
    );
    let mut dec = Decoder::new(file).context("TIFF decoder init failed")?;
    let (width, height) = dec.dimensions().context("Cannot read TIFF dimensions")?;

    let sample_format: u16 = match dec.get_tag(Tag::SampleFormat).ok() {
        Some(Value::Short(sf))    => sf,
        Some(Value::Unsigned(sf)) => sf as u16,
        Some(Value::List(vs))     => vs.into_iter()
            .find_map(|v| match v {
                Value::Short(sf)    => Some(sf),
                Value::Unsigned(sf) => Some(sf as u16),
                _                   => None,
            })
            .unwrap_or(1),
        _ => 1,
    };
    let u32_is_float = sample_format == 3;

    let desc0 = match dec.get_tag(Tag::ImageDescription).ok() {
        Some(Value::Ascii(s)) => s,
        _ => String::new(),
    };
    let strip_offset0: Option<u64> =
        dec.get_tag(Tag::StripOffsets).ok().and_then(value_to_u64);

    let img0 = dec.read_image().context("TIFF read_image failed")?;
    let actual_bps: u64 = match &img0 {
        DecodingResult::U8(_)  | DecodingResult::I8(_)  => 1,
        DecodingResult::U16(_) | DecodingResult::I16(_) => 2,
        DecodingResult::U32(_) | DecodingResult::I32(_) | DecodingResult::F32(_) => 4,
        DecodingResult::U64(_) | DecodingResult::I64(_) | DecodingResult::F64(_) => 8,
    };
    let page0 = decode_result_to_f32(img0, u32_is_float);

    if !dec.more_images() {
        if let Some(p0_off) = strip_offset0 {
            let bpp = width as u64 * height as u64 * actual_bps;
            let total: usize = if let Some(n) = parse_ij_total_pages(&desc0) {
                n
            } else if bpp > 0 {
                let file_size = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
                (file_size.saturating_sub(p0_off) / bpp).max(1) as usize
            } else {
                1
            };
            if total > 1 {
                drop(dec);
                let mut pages = Vec::with_capacity(total);
                pages.push(page0);
                let mut f = File::open(path)
                    .with_context(|| format!("Cannot open TIFF: {path}"))?;
                for i in 1..total {
                    f.seek(SeekFrom::Start(p0_off + i as u64 * bpp))?;
                    let mut buf = vec![0u8; bpp as usize];
                    f.read_exact(&mut buf)
                        .with_context(|| format!("Reading page {i} from {path}"))?;
                    pages.push(raw_bytes_to_f32(
                        &buf, (actual_bps * 8) as u16, u32_is_float, little_endian,
                    ));
                }
                return Ok((pages, width, height));
            }
        }
        return Ok((vec![page0], width, height));
    }

    let mut pages = vec![page0];
    loop {
        dec.next_image().context("TIFF next_image failed")?;
        let img = dec.read_image().context("TIFF read_image failed")?;
        pages.push(decode_result_to_f32(img, u32_is_float));
        if !dec.more_images() { break; }
    }
    Ok((pages, width, height))
}

// ---------------------------------------------------------------------------
// ImageJ description builder
// ---------------------------------------------------------------------------

fn ij_desc_minimal(channels: usize, slices: usize, frames: usize, max_val: f32) -> String {
    let total = channels * slices * frames;
    format!(
        "ImageJ=1.53f\nimages={total}\nchannels={channels}\nslices={slices}\n\
         frames={frames}\nmin=0.0\nmax={max_val:.4}\nmode=grayscale"
    )
}

// ---------------------------------------------------------------------------
// TIFF write dispatch
// ---------------------------------------------------------------------------

fn write_tiff_imagej(
    path:           &str,
    pages:          &[Vec<f32>],
    width:          u32,
    height:         u32,
    ij_desc:        &str,
    meta:           &TiffMeta,
    opts:           &WriteOpts,
    display_ranges: &[(f64, f64)],
) -> Result<()> {
    if opts.fiji_mode {
        write_tiff_fiji(path, pages, width, height, ij_desc, meta, opts.save_u16, display_ranges)
    } else {
        write_tiff_bigtiff(path, pages, width, height, ij_desc, meta, opts.save_u16)
    }
}

// ---------------------------------------------------------------------------
// Fiji/ImageJ large-file TIFF writer
// ---------------------------------------------------------------------------

fn build_ij_display_ranges_metadata(ranges: &[(f64, f64)]) -> (Vec<u8>, Vec<u8>) {
    let n = ranges.len() as u32;
    let header_size: u32 = 12;
    let entry_size:  u32 = n * 16;

    let mut counts = Vec::with_capacity(8);
    counts.extend_from_slice(&header_size.to_le_bytes());
    counts.extend_from_slice(&entry_size.to_le_bytes());

    let mut data = Vec::with_capacity((header_size + entry_size) as usize);
    data.extend_from_slice(&0x494A_494Au32.to_le_bytes());
    data.extend_from_slice(&0x7261_6E67u32.to_le_bytes());
    // Entry count of this type, as ImageJ's TiffEncoder writes it: 1 -- one
    // entry (one byte count in 50838) holding every channel's (min, max).
    // Writing the channel count here is tolerated by ImageJ (nothing follows
    // "rang"), but makes tifffile's ImageJ-metadata parser fail on
    // multi-channel files.
    data.extend_from_slice(&1u32.to_le_bytes());
    for &(min, max) in ranges {
        data.extend_from_slice(&min.to_le_bytes());
        data.extend_from_slice(&max.to_le_bytes());
    }
    (counts, data)
}

fn write_tiff_fiji(
    path:           &str,
    pages:          &[Vec<f32>],
    width:          u32,
    height:         u32,
    ij_desc:        &str,
    meta:           &TiffMeta,
    save_u16:       bool,
    display_ranges: &[(f64, f64)],
) -> Result<()> {
    let bps: u32 = if save_u16 { 2 } else { 4 };
    let bytes_per_page: u32 = (width as u64 * height as u64 * bps as u64)
        .try_into()
        .context("Page too large for StripByteCounts (> 4 GiB per page)")?;

    let sample_fmt:   u16 = if save_u16 { 1 } else { 3 };
    let bits_per_smp: u16 = if save_u16 { 16 } else { 32 };
    let desc_bytes        = ij_desc.as_bytes();
    let desc_stored: u32  = desc_bytes.len() as u32 + 1;

    let (meta_counts, meta_data) = if display_ranges.is_empty() {
        (vec![], vec![])
    } else {
        build_ij_display_ranges_metadata(display_ranges)
    };
    let has_meta = !meta_counts.is_empty();

    let n_tags: u16 = if has_meta { 18 } else { 16 };
    let ifd_end:      u32 = 8 + 2 + n_tags as u32 * 12 + 4;
    let xres_off:     u32 = ifd_end;
    let yres_off:     u32 = xres_off + 8;
    let desc_off:     u32 = yres_off + 8;
    let meta_cnt_off: u32 = desc_off + desc_stored;
    let meta_dat_off: u32 = meta_cnt_off + meta_counts.len() as u32;
    let data_start:   u32 = if has_meta { meta_dat_off + meta_data.len() as u32 } else { meta_cnt_off };

    let mut w = BufWriter::new(
        File::create(path).with_context(|| format!("Cannot create TIFF: {path}"))?,
    );

    w.write_all(b"II")?;
    w.write_all(&42u16.to_le_bytes())?;
    w.write_all(&8u32.to_le_bytes())?;
    w.write_all(&n_tags.to_le_bytes())?;

    let mut entries: Vec<(u16, u16, u32, u32)> = vec![
        (254, 4, 1, 0),
        (256, 4, 1, width),
        (257, 4, 1, height),
        (258, 3, 1, bits_per_smp as u32),
        (259, 3, 1, 1),
        (262, 3, 1, 1),
        (270, 2, desc_stored, desc_off),
        (273, 4, 1, data_start),
        (277, 3, 1, 1),
        (278, 4, 1, height),
        (279, 4, 1, bytes_per_page),
        (282, 5, 1, xres_off),
        (283, 5, 1, yres_off),
        (284, 3, 1, 1),
        (296, 3, 1, meta.res_unit as u32),
        (339, 3, 1, sample_fmt as u32),
    ];
    if has_meta {
        entries.push((50838, 4, 2,                    meta_cnt_off));
        entries.push((50839, 1, meta_data.len() as u32, meta_dat_off));
    }
    entries.sort_unstable_by_key(|e| e.0);

    for (tag, typ, cnt, val) in &entries {
        w.write_all(&tag.to_le_bytes())?;
        w.write_all(&typ.to_le_bytes())?;
        w.write_all(&cnt.to_le_bytes())?;
        w.write_all(&val.to_le_bytes())?;
    }
    w.write_all(&0u32.to_le_bytes())?;
    w.write_all(&meta.xres.0.to_le_bytes())?;
    w.write_all(&meta.xres.1.to_le_bytes())?;
    w.write_all(&meta.yres.0.to_le_bytes())?;
    w.write_all(&meta.yres.1.to_le_bytes())?;
    w.write_all(desc_bytes)?;
    w.write_all(&[0u8])?;
    if has_meta {
        w.write_all(&meta_counts)?;
        w.write_all(&meta_data)?;
    }
    for page in pages {
        if save_u16 {
            for &x in page {
                w.write_all(&(x.clamp(0.0, 65535.0).round() as u16).to_le_bytes())?;
            }
        } else {
            for &x in page { w.write_all(&x.to_le_bytes())?; }
        }
    }
    w.flush()?;
    Ok(())
}

// ---------------------------------------------------------------------------
// BigTIFF writer
// ---------------------------------------------------------------------------

fn write_tiff_bigtiff(
    path:     &str,
    pages:    &[Vec<f32>],
    width:    u32,
    height:   u32,
    ij_desc:  &str,
    meta:     &TiffMeta,
    save_u16: bool,
) -> Result<()> {
    let n_pages = pages.len();
    if n_pages == 0 { return Ok(()); }

    let bps: u64          = if save_u16 { 2 } else { 4 };
    let bpp: u64          = width as u64 * height as u64 * bps;
    let sample_fmt: u16   = if save_u16 { 1 } else { 3 };
    let bits_per_smp: u16 = if save_u16 { 16 } else { 32 };
    let desc_bytes        = ij_desc.as_bytes();
    let desc_stored: u64  = desc_bytes.len() as u64 + 1;

    const N_TAGS_P0: u64 = 16;
    const N_TAGS_PK: u64 = 15;
    let ifd_size_p0: u64 = 8 + N_TAGS_P0 * 20 + 8;
    let ifd_size_pk: u64 = 8 + N_TAGS_PK * 20 + 8;

    let mut ifd_offs  = vec![0u64; n_pages];
    let mut data_offs = vec![0u64; n_pages];
    ifd_offs[0]  = 16;
    data_offs[0] = ifd_offs[0] + ifd_size_p0 + desc_stored;
    for k in 1..n_pages {
        ifd_offs[k]  = data_offs[k - 1] + bpp;
        data_offs[k] = ifd_offs[k] + ifd_size_pk;
    }

    let mut w = BufWriter::new(
        File::create(path).with_context(|| format!("Cannot create TIFF: {path}"))?,
    );
    w.write_all(b"II")?;
    w.write_all(&43u16.to_le_bytes())?;
    w.write_all(&8u16.to_le_bytes())?;
    w.write_all(&0u16.to_le_bytes())?;
    w.write_all(&ifd_offs[0].to_le_bytes())?;

    for (k, page) in pages.iter().enumerate() {
        let is_first  = k == 0;
        let n_tags    = if is_first { N_TAGS_P0 } else { N_TAGS_PK };
        let strip_off = data_offs[k];
        let next_ifd  = if k + 1 < n_pages { ifd_offs[k + 1] } else { 0 };
        let desc_off: u64 = ifd_offs[0] + ifd_size_p0;
        let xres_val: u64 = (meta.xres.0 as u64) | ((meta.xres.1 as u64) << 32);
        let yres_val: u64 = (meta.yres.0 as u64) | ((meta.yres.1 as u64) << 32);

        let mut entries: Vec<(u16, u16, u64, u64)> = vec![
            (254, 4,  1, 0),
            (256, 4,  1, width as u64),
            (257, 4,  1, height as u64),
            (258, 3,  1, bits_per_smp as u64),
            (259, 3,  1, 1),
            (262, 3,  1, 1),
            (273, 16, 1, strip_off),
            (277, 3,  1, 1),
            (278, 4,  1, height as u64),
            (279, 16, 1, bpp),
            (282, 5,  1, xres_val),
            (283, 5,  1, yres_val),
            (284, 3,  1, 1),
            (296, 3,  1, meta.res_unit as u64),
            (339, 3,  1, sample_fmt as u64),
        ];
        if is_first { entries.push((270, 2, desc_stored, desc_off)); }
        entries.sort_unstable_by_key(|e| e.0);

        w.write_all(&n_tags.to_le_bytes())?;
        for (tag, typ, cnt, val) in &entries {
            w.write_all(&tag.to_le_bytes())?;
            w.write_all(&typ.to_le_bytes())?;
            w.write_all(&cnt.to_le_bytes())?;
            w.write_all(&val.to_le_bytes())?;
        }
        w.write_all(&next_ifd.to_le_bytes())?;
        if is_first {
            w.write_all(desc_bytes)?;
            w.write_all(&[0u8])?;
        }
        if save_u16 {
            for &x in page {
                w.write_all(&(x.clamp(0.0, 65535.0).round() as u16).to_le_bytes())?;
            }
        } else {
            for &x in page { w.write_all(&x.to_le_bytes())?; }
        }
    }
    w.flush()?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Decode helpers
// ---------------------------------------------------------------------------

fn parse_ij_total_pages(desc: &str) -> Option<usize> {
    parse_ij_key(desc, "images=")
}

fn value_to_u64(v: Value) -> Option<u64> {
    match v {
        Value::Byte(n)        => Some(n as u64),
        Value::Short(n)       => Some(n as u64),
        Value::Unsigned(n)    => Some(n as u64),
        Value::UnsignedBig(n) => Some(n),
        Value::Ifd(n)         => Some(n as u64),
        Value::IfdBig(n)      => Some(n),
        Value::List(vs)       => vs.into_iter().find_map(value_to_u64),
        _                     => None,
    }
}

fn decode_result_to_f32(img: DecodingResult, u32_is_float: bool) -> Vec<f32> {
    match img {
        DecodingResult::F32(v) => v,
        DecodingResult::F64(v) => v.into_iter().map(|x| x as f32).collect(),
        DecodingResult::U8(v)  => v.into_iter().map(|x| x as f32).collect(),
        DecodingResult::U16(v) => v.into_iter().map(|x| x as f32).collect(),
        DecodingResult::U32(v) => {
            if u32_is_float { v.into_iter().map(f32::from_bits).collect() }
            else             { v.into_iter().map(|x| x as f32).collect() }
        }
        DecodingResult::U64(v) => v.into_iter().map(|x| x as f32).collect(),
        DecodingResult::I8(v)  => v.into_iter().map(|x| x as f32).collect(),
        DecodingResult::I16(v) => v.into_iter().map(|x| x as f32).collect(),
        DecodingResult::I32(v) => v.into_iter().map(|x| x as f32).collect(),
        DecodingResult::I64(v) => v.into_iter().map(|x| x as f32).collect(),
    }
}

fn raw_bytes_to_f32(buf: &[u8], bits_per_sample: u16, is_float: bool, little_endian: bool) -> Vec<f32> {
    match bits_per_sample {
        8  => buf.iter().map(|&b| b as f32).collect(),
        16 => buf.chunks_exact(2).map(|c| {
            let v = if little_endian { u16::from_le_bytes([c[0], c[1]]) }
                    else             { u16::from_be_bytes([c[0], c[1]]) };
            v as f32
        }).collect(),
        32 => buf.chunks_exact(4).map(|c| {
            let bits = if little_endian { u32::from_le_bytes([c[0], c[1], c[2], c[3]]) }
                       else             { u32::from_be_bytes([c[0], c[1], c[2], c[3]]) };
            if is_float { f32::from_bits(bits) } else { bits as f32 }
        }).collect(),
        _  => buf.iter().map(|&b| b as f32).collect(),
    }
}
