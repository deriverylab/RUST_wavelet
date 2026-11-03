# Wavelet Filter — User Manual

**Version 1.03 — Copyright 2026 Emmanuel Derivery (DeriveryLab)**

Rust port of `Wavelet_filter_func.m` (Fabrice Cordelières / DeriveryLab 2008).  
Applies a multi-scale wavelet *à trous* bandpass filter to every frame of a TIFF stack and writes a Fiji/ImageJ-compatible output TIFF.

Two implementations of the same filter, with identical output pixels, and two ways to run it from Fiji:

- **`wavelet` binary** (Rust, CPU or CUDA GPU): command line and the processing pipeline (Processing_suite / Processing_suiteR denoising).
- **Fiji macro** `wavelet_a_trous.ijm` — **Plugins › Macros › Wavelet a trous filter** (installed in StartupMacros): runs the binary (multiCPU, monoCPU or **GPU**) on the image's *file on disk* — the image must be a saved TIFF, unsaved changes are ignored — or, with no image open, on a folder.
- **Fiji plugin** `Wavelet_A_Trous.jar` (pure Java, CPU): **Process › Filters › Wavelet a trous filter...**: filters the image *as it is in memory* (any format, unsaved edits included) into a new image, or a folder with no image open; recordable in macros.

---

## Table of contents

1. [Building](#building)
2. [Fiji plugin](#fiji-plugin)
3. [Quick start](#quick-start)
4. [Algorithm](#algorithm)
5. [All options](#all-options)
6. [Dimension detection](#dimension-detection)
7. [Output format](#output-format)
8. [CPU mode](#cpu-mode)
9. [GPU mode](#gpu-mode)
10. [Common workflows](#common-workflows)
11. [Examples](#examples)
12. [Validation](#validation)

---

## Building

```
cargo build --release                                           # Windows
cargo build --release                                          # Linux (native gnu — required for CUDA)
sh fiji_plugin/build.sh                                         # Fiji plugin (JDK 8+, Java 8 bytecode)
```

> **Note:** the Linux build must target the native GNU toolchain (not `x86_64-unknown-linux-musl`) because the CUDA runtime requires glibc.

The binary is written to `target\release\wavelet.exe` (Windows) or `target/release/wavelet` (Linux); the plugin to `fiji_plugin\Wavelet_A_Trous.jar` (only `ij.jar` needed, no native code). `build_all.bat` builds both and deploys the jar to the `plugins\` folder of Fiji@deriverylab and the cluster's Fiji@scheduler_linux. The jar is committed to git, ready to drop into any Fiji `plugins` folder; `build_all.bat` rebuilds it only when a file in `fiji_plugin/src` or `plugins.config` is newer than it — after changing the plugin, commit the rebuilt jar with the sources.

---

## Fiji plugin

**Process › Filters › Wavelet a trous filter...**

| Situation | What it does |
|-----------|--------------|
| An image is open | Filters every plane (all channels, slices, frames) of the image **as it is in memory** — no need to save it first, any file format Fiji can open — into a new image `{title}_wavelet.tif` with the same dimensions, calibration and channel LUTs (display range 0 … max per channel). The original is untouched. |
| No image open | Asks for a folder and filters every `.tif` / `.tiff` in it into `{name}_wavelet.tif` next to it, skipping files already ending in `_wavelet` (same as the binary's folder mode). |

Options: `k1`, `k2` (first / last wavelet plane, default 1 / 8), *Average output with source data* (default on), *f32* (32-bit float output; default 16-bit unsigned). RGB images are refused (split the channels first). **Esc** cancels. Threads: *Edit › Options › Memory & Threads*.

The plugin is recordable and can be called from macros:

```
run("Wavelet a trous filter...", "k1=1 k2=8 average");              // current image -> new image
run("Wavelet a trous filter...", "k1=1 k2=4 f32");                  // no averaging, 32-bit output
run("Wavelet a trous filter...", "folder=[D:/data/raw] k1=1 k2=8 average");   // no image open: folder mode
```

The plugin computes on the CPU only. Its speed is that of the binary's CPU mode (see [Validation](#validation)); for very large stacks or batches on a machine with a CUDA GPU, the macro **Plugins › Macros › Wavelet a trous filter** with *Computation: GPU* (the binary's `--gpu` mode) is faster. The macro finds the binary in Fiji's `plugins` folder, else on the NAS (`Image_processing_repo\standalone\RUST_wavelet`); `build_all.bat` keeps it in the four StartupMacros (between its `@@WAVELET_ATROUS_RUST_*@@` markers, via `update_startup_macro.ps1`).

Sources: `fiji_plugin/src/` (`Wavelet_A_Trous.java` = dialog, image and folder modes; `wavelet/WaveletFilter.java` = the filter). `fiji_plugin/test/parity.py` runs the binary and the plugin's code path (`test/WaveletBench.java`, outside Fiji) on a folder of TIFFs and checks the pixels are identical — run it after any change to either implementation.

---

## Quick start

```
wavelet --input raw.tif --output filtered.tif
```

Applies the default à trous bandpass (scales k1 = 1 through k2 = 8) to every frame of `raw.tif` and writes `filtered.tif` as a 16-bit unsigned integer Fiji-compatible TIFF.

**Batch (folder) mode** — process every TIFF in a directory in one call:

```
wavelet --input /data/raw/
```

Finds all `.tif` / `.tiff` files in `/data/raw/` (skipping any already named `*_wavelet.*`), applies the filter to each, and writes `{stem}_wavelet.tif` alongside the originals. Pass `--output /data/filtered/` to write outputs to a different directory (filenames unchanged when an explicit output directory is given).

---

## Algorithm

The *à trous* (with holes) wavelet decomposes an image into a set of detail planes at increasing spatial scales.  
Each detail plane **W_j** is the signed difference between successive Gaussian-smoothed versions of the image:

```
C_j   = Gaussian(image, σ = j, radius = 10·j)
W_j   = C_j − C_{j+1}
```

The output is the sum of the selected bands, in **float32**:

```
output = Σ W_j   for j = k1 … k2   =   C_k1 − C_{k2+1}
```

Every `C_j` is a blur of the *original* image, so the sum telescopes: only the two blurs `C_k1` and `C_{k2+1}` are computed (since v1.03; v1.02 computed all k2 − k1 + 2 of them and summed the bands — 4.5× more work at the default k1 = 1, k2 = 8, same result up to float32 rounding, see [Validation](#validation)).

Bands are **not** clamped per-scale; the result is clamped to `[0, 65535]` only at the end (matching the MATLAB GPU float32 path), in 32-bit output too. This differs from the original MATLAB uint16 path where negative differences underflowed to zero at each scale.

The Gaussian kernel at scale **j** has σ = j and a half-width of 10·j pixels (total kernel size = 20·j + 1), identical to `finitegausspsf(20·j, j, 1, 0, [10·j  10·j])` in the MATLAB original.  
Boundary conditions are **circular** (periodic) in both X and Y.

### Scale selection guide

| k1 | k2 | Passes | Typical use |
|----|----|--------------------------------------------------------------------|
| 1  | 1  | finest detail only (σ 1 → 2) | single-molecule / bead spots |
| 1  | 2  | two finest scales | sub-resolution puncta |
| 2  | 3  | intermediate structures | filaments, small organelles |
| 1  | 8  | broad bandpass *(default)* | general enhancement, all detail scales |

Larger values of k2 include larger structures; larger values of k1 suppress fine noise.

---

## All options

| Option | Default | Description |
|--------|---------|-------------|
| `--input PATH` | *(required)* | Input TIFF file (8/16-bit integer or 32-bit float, single or multi-frame), **or a directory** for batch mode |
| `--output PATH` | auto | Single-file mode: output TIFF path. Batch mode: output directory (outputs written as `{stem}_wavelet.tif`; pass an explicit directory to preserve original filenames). In batch mode, `--output` is optional — defaults to writing alongside inputs |
| `--k1 N` | `1` | First (finest) wavelet scale to include (≥ 1) |
| `--k2 N` | `8` | Last (coarsest) wavelet scale to include (≥ k1) |
| `--average` | off | Average the filtered image with the original: `output = (filtered + original) / 2` |
| `--nC N` | *(from metadata)* | Number of channels — override the value in the input metadata |
| `--nZ N` | *(from metadata)* | Number of Z slices — override the value in the input metadata |
| `--nT N` | *(from metadata)* | Number of timepoints — override the value in the input metadata |
| `--f32` | off | Save output as 32-bit float. Default (without this flag) is 16-bit unsigned integer |
| `--fiji-mode` | `true` | Fiji large-file TIFF (single IFD). Pass `--fiji-mode=false` for standard BigTIFF |
| `--threads N` | `0` (all CPUs) | CPU threads for parallel frame processing. Capped at logical CPU count. Ignored when `--gpu` is active |
| `--gpu` | off | Use GPU (CUDA) for convolutions |
| `--gpu-id N` | `0` | GPU device index (0-based). Auto-selects least-busy GPU if the chosen device is > 50% utilised |
| `--tpb N` | `256` | CUDA threads per block (GPU mode only) |

---

## Dimension detection

The tool reads `channels=`, `slices=`, and `images=` from the ImageJ `ImageDescription` tag of the input TIFF.  
The number of timepoints is inferred as `nT = total_frames / (nC × nZ)`.

If no metadata is present, the default is `nC = 1`, `nZ = 1`, `nT = total_frames`.

Use `--nC`, `--nZ`, or `--nT` to override any value — useful when:

- the input TIFF was written by software that omits dimension metadata, or
- you want to reinterpret an existing stack with different dimensions.

---

## Output format

All pages are processed identically and written in the same page order as the input.  
Per-channel display ranges (min = 0, max = brightest pixel in that channel) are stored in ImageJ binary metadata tags 50838/50839 and applied automatically when the file is opened in Fiji.

### Pixel type

| Flag | Type | Notes |
|------|------|-------|
| *(none)* | 16-bit unsigned int | Default; sum clamped to [0, 65535] and rounded |
| `--f32` | 32-bit float | Exact float32 filtered values; doubles file size |

### TIFF format

| Flag | Format | Notes |
|------|--------|-------|
| `--fiji-mode=true` *(default)* | Fiji large-file TIFF | Single IFD, contiguous pages. Display ranges written. Recommended for Fiji |
| `--fiji-mode=false` | BigTIFF | One IFD per page. No display-range tags. Use for very large files outside Fiji |

---

## CPU mode

By default the tool runs on the CPU using Rayon for parallel frame processing.

```
wavelet --input stack.tif --output filtered.tif --threads 8
```

All frames are processed in parallel up to `--threads` workers (capped at the number of logical CPUs).  
Besides the whole input and output stacks (held in memory as float32), each worker needs a few frame-sized working buffers (the two blurs and a temporary).

Setting `--threads 1` processes frames sequentially — useful for debugging or when memory is tight.

---

## GPU mode

Enable with `--gpu`. Kernels are compiled at runtime via NVRTC for the detected GPU compute capability — no pre-compiled PTX is needed.

```
wavelet --input stack.tif --output filtered.tif --gpu
```

GPU processing is **sequential per frame**: the device buffers are pre-allocated once and reused across all frames to avoid repeated allocation overhead.  
For large stacks with many frames, GPU mode is typically fastest because the convolution kernels (especially at large scales) are highly parallelisable.

### GPU selection

| Scenario | Behaviour |
|----------|-----------|
| `--gpu-id 0` *(default)* | Uses GPU 0 |
| GPU is > 50% utilised | Automatically selects the least-busy GPU among all detected devices |
| `--gpu-id N` with N ≥ device count | Falls back to GPU 0 with a warning |

### Kernel sizes and GPU occupancy

At large scales (k2 ≥ 4) the convolution kernels become wide (radius = 10·k2 pixels), which increases register pressure per thread. Reducing `--tpb` (e.g. `--tpb 128`) can improve occupancy on some architectures.

---

## Common workflows

### Workflow 1 — Bandpass filter a single channel stack

```bash
wavelet --input raw.tif --output filtered.tif
```

---

### Workflow 2 — Finest scale only (single-molecule detection)

```bash
wavelet --input raw.tif --output spots.tif --k1 1 --k2 1
```

---

### Workflow 3 — Enhance structures and blend with original

```bash
wavelet --input raw.tif --output enhanced.tif --k1 1 --k2 3 --average
```

Produces `(filtered + original) / 2` — retains low-frequency background while boosting structure contrast.

---

### Workflow 4 — Multi-channel hyperstack, 16-bit output

```bash
wavelet --input hyperstack.tif --output hyperstack_filtered.tif
```

Dimensions are read from the input metadata; all channels and timepoints are filtered identically. Pages are filtered in the file's page order and written with ImageJ's channel-slice-frame order: a file whose ImageJ metadata says otherwise (e.g. `order=zct` in Micro-Manager OME-TIFFs) comes out with channels and slices mislabelled — open it in Fiji and use the plugin instead.

---

### Workflow 5 — Override dimensions for a stack without metadata

```bash
wavelet --input raw.tif --output filtered.tif --nC 3 --nZ 20 --nT 10
```

---

### Workflow 6 — GPU on a specific device

```bash
wavelet --input large_stack.tif --output filtered.tif --gpu --gpu-id 1
```

---

### Workflow 7 — Batch filter a folder of stacks

Process every TIFF in a directory in one call. A `GpuContext` (when `--gpu` is used) is compiled once and reused across all files.

```bash
# In-place: outputs written as {stem}_wavelet.tif alongside the originals
wavelet --input /data/raw/

# GPU batch, separate output directory (filenames unchanged)
wavelet --input /data/raw/ --output /data/filtered/ --gpu

# CPU batch, 16-bit output, custom scales
wavelet --input /data/raw/ --output /data/filtered/ --k1 1 --k2 4
```

Files already named `*_wavelet.*` are automatically skipped, so re-running the command on a partially processed folder is safe.

---

### Workflow 8 — Wavelet filter followed by spectral unmixing

```bash
# Step 1: bandpass filter the raw hyperstack
wavelet --input raw_hyperstack.tif --output wavelet.tif

# Step 2: run spectral unmixing on the filtered stack
rlsu_fast --input wavelet.tif --output unmixed.tif ...
```

---

## Examples

```bash
# Default bandpass (scales 1–8), 16-bit output
wavelet --input raw.tif --output filtered.tif

# Single finest scale, 16-bit output
wavelet --input raw.tif --output spots.tif --k1 1 --k2 1

# Broad bandpass with averaging blend
wavelet --input raw.tif --output enhanced.tif --k1 1 --k2 4 --average

# 12 CPU threads
wavelet --input stack.tif --output filtered.tif --threads 12

# GPU, auto scale and threads
wavelet --input large_stack.tif --output filtered.tif --gpu

# GPU on device 1, smaller thread block for wide kernels
wavelet --input stack.tif --output filtered.tif --gpu --gpu-id 1 --k2 5 --tpb 128

# Force dimension override
wavelet --input raw.tif --output filtered.tif --nC 2 --nZ 15 --nT 50

# BigTIFF output (no Fiji display-range tags)
wavelet --input raw.tif --output filtered.tif --fiji-mode=false

# 32-bit float output
wavelet --input raw.tif --output filtered.tif --f32

# Batch (folder) mode — in-place, outputs as {stem}_wavelet.tif
wavelet --input /data/raw/

# Batch mode — GPU, output to separate folder
wavelet --input /data/raw/ --output /data/filtered/ --gpu

# Batch mode — CPU, k1=1 k2=4, 16-bit (default)
wavelet --input /data/raw/ --output /data/filtered/ --k1 1 --k2 4
```

---

---

## Validation

The Rust port was validated against the original MATLAB `Wavelet_filter_func.m` (GPU path) on a real dataset (3 positions × 20 frames × 2 channels × 1200 × 1200 pixels; k1=1, k2=8) on 2026-06-05, using `compare_outputs.py` for pixel-by-pixel TIFF comparison.

**Root cause of initial discrepancy:** the original Rust code used a point-sampled Gaussian kernel. The MATLAB code uses `finitegausspsf.m` which implements an erf-integrated pixel model — each kernel coefficient integrates the Gaussian over a full pixel width rather than sampling it at the pixel centre. Replacing the point-sampled kernel with the erf-integrated model reduced the discrepancy from ~47% of pixels (max|diff|=584) to essentially zero.

| Output | Result |
|--------|--------|
| Pixel values | **0.022–0.032 % of pixels differ by ±1; all others identical** |
| max \|diff\| | **1** (across all positions and frames) |

The remaining ±1 differences are due to **GPU floating-point non-determinism**: parallel CUDA threads accumulate floating-point sums in a non-deterministic order, and since floating-point addition is not associative, tiny per-iteration differences arise at a small fraction of pixels. This is inherent to GPU computation and identical in nature to the differences seen in the `rlsu_fast` validation.

### v1.03 (two blurs instead of all scales) and the Fiji plugin — 2026-11-03

v1.03 against v1.02 (the deployed binary), CPU and GPU, on 8/16/32-bit inputs from 1×64 and 7×5 px up to 1 GB stacks (Micro-Manager, MetaMorph, Betzig ER, Ximea 8-channel, 2000-frame stack), k1/k2 = 1/8, 2/5, 3/3, with and without `--average`:

| Output | Result |
|--------|--------|
| 16-bit (default) | **identical**, every file and setting (1.37 × 10⁹ pixels on the large files alone) |
| 32-bit float, real data | identical (smooth images: every subtraction of the band sum was already exact) |
| 32-bit float, synthetic spots on a dark background | ≤ 4.8 % of pixels differ, by ≤ 0.001 (float32 rounding of the 8-band sum) |

Linux and Windows v1.03 outputs are byte-identical (CPU).

**Plugin vs binary (CPU):** identical pixels on all the files and settings above (`fiji_plugin/test/parity.py`): the Java code performs the same float operations in the same order. For Micro-Manager OME-TIFFs (`order=zct`) the planes are the same but in a different order — the binary keeps the file's page order (see Workflow 4), the plugin Fiji's. Also checked in ImageJ 1.54p through the menu command: macro options, composite mode / channel LUTs / calibration kept, an image edited in memory and never saved, folder mode (skips `*_wavelet.tif`, upper-case `.TIFF`), outputs identical to the binary's.

**Speed** (i7-14700K, 28 threads, GTX 1080 Ti; default k1 = 1, k2 = 8, `--average`; best of 3; binary times include reading and writing the files, plugin = filtering only, the image being already open in Fiji):

| Stack | v1.02 CPU | v1.03 CPU | v1.03 GPU | Fiji plugin |
|-------|-----------|-----------|-----------|-------------|
| Betzig ER, 186 × 860 × 613 | 5.6 s | 1.6 s | 1.2 s | 1.8 s |
| Ximea, 8 ch × 54 z × 1232 × 1028 (1 GB) | 31.6 s | 9.1 s | 5.4 s | 8.9 s |
| 2000 frames × 600 × 600 (1.4 GB) | 43.1 s | 12.2 s | 7.6 s | 13.0 s |

---

*wavelet — © 2026 Emmanuel Derivery, Derivery Lab, MRC Laboratory of Molecular Biology*
