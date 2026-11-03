"""Fiji plugin vs wavelet binary (CPU) parity: runs both on each TIFF and compares the pixels.
Expected: identical (same float operations in the same order). Status:
  OK       identical planes in the same order
  OK-ORDER identical planes, different order: the binary keeps the file's page order, Fiji follows
           the ImageJ "order=" key (e.g. Micro-Manager OME-TIFFs, order=zct; the binary then
           mislabels channels/slices, the plugin does not)
  DIFF     pixel values differ
ImageJ dimensions and resolution tags are printed for information only: for a plain stack without
ImageJ metadata the binary writes frames (T) where Fiji has slices (Z), and the binary copies the
input's resolution tags (1/1 when absent) where ImageJ writes its own calibration.

  python -I parity.py DATA_DIR OUT_DIR [file1,file2,...] [config1,config2,...]

DATA_DIR holds the input .tif files (default: all of them). Build first: sh ../build.sh.
Paths of the binary, Fiji's Java and ImageJ jar: see the constants below.
"""
import os, subprocess, sys, time
import numpy as np, tifffile

HERE = os.path.dirname(os.path.abspath(__file__))
PLUGIN = os.path.dirname(HERE)
WAVELET = os.path.join(PLUGIN, "..", "target", "release", "wavelet.exe")
FIJI = r"C:\Users\User\OneDrive - MRC Laboratory of Molecular Biology\programmes\Lab_common\Fiji@deriverylab"
JAVA = os.path.join(FIJI, r"java\win64\jdk1.8.0_172\jre\bin\java.exe")
CP = ";".join([os.path.join(FIJI, "jars", "ij-1.54p.jar"), os.path.join(PLUGIN, "Wavelet_A_Trous.jar"),
               os.path.join(PLUGIN, "build", "test-classes")])
THREADS = os.cpu_count()

CONFIGS = {  # name: (k1, k2, average, f32)
    "u16_avg":    (1, 8, True,  False),
    "u16":        (1, 8, False, False),
    "f32_avg":    (1, 8, True,  True),
    "f32_k2-5":   (2, 5, False, True),
    "u16_k3-3":   (3, 3, False, False),
}

def ij_dims(path):
    with tifffile.TiffFile(path) as t:
        md = t.imagej_metadata or {}
        p = t.pages[0]
        res = tuple(p.tags[k].value for k in ("XResolution", "YResolution") if k in p.tags)
        return (md.get("channels", 1), md.get("slices", 1), md.get("frames", 1)), res

def main():
    data, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    files = sys.argv[3].split(",") if len(sys.argv) > 3 and sys.argv[3] else sorted(
        f[:-4] for f in os.listdir(data) if f.lower().endswith(".tif"))
    configs = sys.argv[4].split(",") if len(sys.argv) > 4 else list(CONFIGS)
    bad = 0
    for f in files:
        src = os.path.join(data, f + ".tif")
        for name in configs:
            k1, k2, avg, f32 = CONFIGS[name]
            r_out, j_out = (os.path.join(out, f"{f}__{name}__{s}.tif") for s in ("rust", "java"))
            args = [WAVELET, "--input", src, "--output", r_out, "--k1", str(k1), "--k2", str(k2), "--threads", "0"]
            args += ["--average"] * avg + ["--f32"] * f32
            t = time.perf_counter()
            subprocess.run(args, check=True, capture_output=True)
            t_rust = time.perf_counter() - t
            j = subprocess.run([JAVA, "-Xmx16g", "-cp", CP, "WaveletBench", src, j_out, str(k1), str(k2),
                                str(int(avg)), str(int(f32)), str(THREADS)], check=True, capture_output=True, text=True)
            a, b = tifffile.imread(r_out), tifffile.imread(j_out)
            if a.dtype != b.dtype or a.size != b.size:
                status, detail = "DIFF", f" dtype {a.dtype}/{b.dtype} shape {a.shape}/{b.shape}"
            elif np.array_equal(a.ravel(), b.ravel()):
                status, detail = "OK", ""
            else:
                pa, pb = (x.reshape(-1, x.shape[-2] * x.shape[-1]) for x in (a, b))
                if sorted(p.tobytes() for p in pa) == sorted(p.tobytes() for p in pb):
                    status, detail = "OK-ORDER", ""
                else:
                    status = "DIFF"
                    detail = f" {np.count_nonzero(a != b):,} px differ, max |d| {np.abs(a.astype(np.float64) - b).max():.4g}"
            bad += status == "DIFF"
            (dr, rr), (dj, rj) = ij_dims(r_out), ij_dims(j_out)
            if dr != dj or rr != rj:
                detail += f"  [info: CZT {dr}/{dj} res {rr}/{rj}]"
            print(f"{status:8s} {f:14s} {name:9s} {a.dtype}{detail}  rust {t_rust:.2f}s | java {j.stdout.strip()}", flush=True)
    print("ALL PIXELS IDENTICAL" if bad == 0 else f"{bad} DIFFERENCE(S)")
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
