package wavelet;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Future;

/**
 * Wavelet a trous (discrete) band-pass filter with a Gaussian wavelet, one 2D plane at a time.
 * Java port of the CPU path of RUST_wavelet (src/main.rs, v1.03):
 * <pre>
 *   C_j  = image blurred by a Gaussian of sigma j px (radius 10*j, erf-integrated pixel model, finitegausspsf.m)
 *   out  = sum over j = k1..k2 of (C_j - C_j+1) = C_k1 - C_k2+1      (the band sum telescopes)
 *   out  = (out + image) / 2                                          (if average)
 *   out  = clamp(out, 0, 65535)
 * </pre>
 * Blurs are separable with periodic boundaries (MATLAB imfilter 'circular'; the radius may exceed
 * the image size). Every float operation is done in the same order as the Rust CPU path, so the
 * results are the same to the bit (Java never fuses multiply-adds; Rust does not either).
 * Rows of each pass are split over the threads of the given pool.
 */
public final class WaveletFilter {
	private final int w, h;
	private final boolean average;
	private final float[] kLo, kHi;
	private final int[] wrapXLo, wrapXHi, wrapYLo, wrapYHi;
	private final float[] tmp, cLo;
	private final ExecutorService pool;
	private final int nTasks;

	/** Filter for w x h planes keeping wavelet planes k1..k2 (1 <= k1 <= k2). */
	public WaveletFilter(int w, int h, int k1, int k2, boolean average, ExecutorService pool, int threads) {
		if (k1 < 1 || k2 < k1)
			throw new IllegalArgumentException("need 1 <= k1 <= k2 (got k1=" + k1 + ", k2=" + k2 + ")");
		this.w = w;
		this.h = h;
		this.average = average;
		kLo = gaussianKernel(k1);
		kHi = gaussianKernel(k2 + 1);
		wrapXLo = wrap(w, kLo.length / 2);
		wrapXHi = wrap(w, kHi.length / 2);
		wrapYLo = wrap(h, kLo.length / 2);
		wrapYHi = wrap(h, kHi.length / 2);
		tmp = new float[w * h];
		cLo = new float[w * h];
		this.pool = pool;
		nTasks = Math.max(1, Math.min(threads, h));
	}

	/**
	 * Filters one plane: src (w*h raw pixel values) into out (w*h, clamped to [0, 65535]).
	 * Not reentrant: one call at a time per instance (the working planes are shared).
	 */
	public void filter(final float[] src, final float[] out) throws InterruptedException {
		forRows(new RowTask() {
			public void rows(int y0, int y1) { hPass(src, tmp, kLo, wrapXLo, y0, y1); }
		});
		forRows(new RowTask() {
			public void rows(int y0, int y1) { vPass(tmp, cLo, kLo, wrapYLo, y0, y1, null, null); }
		});
		forRows(new RowTask() {
			public void rows(int y0, int y1) { hPass(src, tmp, kHi, wrapXHi, y0, y1); }
		});
		forRows(new RowTask() {
			public void rows(int y0, int y1) { vPass(tmp, out, kHi, wrapYHi, y0, y1, cLo, src); }
		});
	}

	/** Horizontal convolution of rows y0..y1-1, periodic in x. */
	private void hPass(float[] src, float[] dst, float[] k, int[] wrapX, int y0, int y1) {
		float[] ext = new float[wrapX.length], acc = new float[w];
		for (int y = y0; y < y1; y++) {
			int row = y * w;
			for (int i = 0; i < ext.length; i++)
				ext[i] = src[row + wrapX[i]];
			Arrays.fill(acc, 0f);
			for (int t = 0; t < k.length; t++) {
				float kv = k[t];
				for (int x = 0; x < w; x++)
					acc[x] += ext[x + t] * kv;
			}
			System.arraycopy(acc, 0, dst, row, w);
		}
	}

	/**
	 * Vertical convolution of output rows y0..y1-1, periodic in y. With lo != null this is the
	 * last pass: dst = clamp(lo - blur) (averaged with src first if requested) instead of blur.
	 */
	private void vPass(float[] src, float[] dst, float[] k, int[] wrapY, int y0, int y1, float[] lo, float[] orig) {
		float[] acc = new float[w];
		for (int y = y0; y < y1; y++) {
			Arrays.fill(acc, 0f);
			for (int t = 0; t < k.length; t++) {
				int base = wrapY[y + t] * w;
				float kv = k[t];
				for (int x = 0; x < w; x++)
					acc[x] += src[base + x] * kv;
			}
			int row = y * w;
			if (lo == null) {
				System.arraycopy(acc, 0, dst, row, w);
				continue;
			}
			for (int x = 0; x < w; x++) {
				float v = lo[row + x] - acc[x];
				if (average)
					v = (v + orig[row + x]) * 0.5f;
				dst[row + x] = v < 0f ? 0f : (v > 65535f ? 65535f : v);
			}
		}
	}

	private interface RowTask {
		void rows(int y0, int y1);
	}

	/** Runs task over all rows, split into nTasks contiguous blocks, and waits for all of them. */
	private void forRows(final RowTask task) throws InterruptedException {
		if (nTasks == 1 || pool == null) {
			task.rows(0, h);
			return;
		}
		List<Callable<Void>> blocks = new ArrayList<Callable<Void>>(nTasks);
		for (int i = 0; i < nTasks; i++) {
			final int y0 = (int) ((long) h * i / nTasks), y1 = (int) ((long) h * (i + 1) / nTasks);
			blocks.add(new Callable<Void>() {
				public Void call() { task.rows(y0, y1); return null; }
			});
		}
		for (Future<Void> f : pool.invokeAll(blocks)) {
			try {
				f.get();
			} catch (ExecutionException e) {
				Throwable c = e.getCause();
				throw c instanceof RuntimeException ? (RuntimeException) c : new RuntimeException(c);
			}
		}
	}

	/** wrap[i] = (i - r) mod n for i in 0 .. n+2r-1: the periodic index of padded position i. */
	private static int[] wrap(int n, int r) {
		int[] idx = new int[n + 2 * r];
		for (int i = 0; i < idx.length; i++)
			idx[i] = Math.floorMod(i - r, n);
		return idx;
	}

	/**
	 * Normalized 1D Gaussian of sigma j, radius 10*j, each coefficient the integral over the pixel:
	 * erf((x+0.5)/(sqrt(2)*sigma)) - erf((x-0.5)/(sqrt(2)*sigma)) (matches finitegausspsf.m).
	 */
	public static float[] gaussianKernel(int j) {
		int radius = 10 * j;
		float sqrt2Sigma = (float) Math.sqrt(2.0) * j;
		float[] k = new float[2 * radius + 1];
		for (int i = 0; i < k.length; i++) {
			float x = i - radius;
			k[i] = erf((x + 0.5f) / sqrt2Sigma) - erf((x - 0.5f) / sqrt2Sigma);
		}
		float sum = 0f;
		for (float v : k)
			sum += v;
		for (int i = 0; i < k.length; i++)
			k[i] /= sum;
		return k;
	}

	private static final float P = 0.3275911f;
	private static final float A0 = 0.254829592f, A1 = -0.284496736f, A2 = 1.421413741f, A3 = -1.453152027f, A4 = 1.061405429f;

	/** Abramowitz & Stegun 7.1.26 erf approximation (max error 1.5e-7), in float as in the Rust code. */
	static float erf(float x) {
		float sign = x < 0f ? -1f : 1f;
		x = Math.abs(x);
		float t = 1f / (1f + P * x);
		float poly = t * (A0 + t * (A1 + t * (A2 + t * (A3 + t * A4))));
		return sign * (1f - poly * (float) Math.exp(-x * x));
	}
}
