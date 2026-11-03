import numpy as np
import tifffile

wavelet_dir = r"C:\Users\User\OneDrive - MRC Laboratory of Molecular Biology\programmes\Claude_projects\RUST_wavelet"

ref  = tifffile.imread(f"{wavelet_dir}/denoised-new/2026-01-20-HL-3_p1.tif").astype(np.int32)
rust = tifffile.imread(f"{wavelet_dir}/denoised-rust-v102/2026-01-20-HL-3_p1.tif").astype(np.int32)

diff = rust - ref
print(f"Shape: {diff.shape}")
print(f"Diff range: {diff.min()} to {diff.max()}")
print(f"Rust > Ref (positive): {(diff > 0).sum():,}")
print(f"Rust < Ref (negative): {(diff < 0).sum():,}")
print(f"Equal: {(diff == 0).sum():,}")
print()

abs_diff = np.abs(diff)
vals, counts = np.unique(abs_diff[abs_diff != 0], return_counts=True)
print("Top 20 most common |diff| values:")
idx = np.argsort(counts)[::-1][:20]
for v, c in zip(vals[idx], counts[idx]):
    print(f"  |diff|={v}: {c:,} pixels")
print()
print("Distribution of |diff| > 10:")
print(f"  >10:  {(abs_diff > 10).sum():,}")
print(f"  >50:  {(abs_diff > 50).sum():,}")
print(f"  >100: {(abs_diff > 100).sum():,}")
