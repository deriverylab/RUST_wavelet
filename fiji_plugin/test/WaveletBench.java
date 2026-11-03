import ij.IJ;
import ij.ImagePlus;

import java.util.concurrent.ExecutorService;

/**
 * Parity / speed harness (not in the jar): filters one TIFF with the plugin's code path, outside Fiji.
 *   java -cp ij.jar;Wavelet_A_Trous.jar;test-classes WaveletBench in.tif out.tif k1 k2 average(0|1) f32(0|1) threads
 * Prints open / filter / save times; compare out.tif with the wavelet binary's output (test/parity.py).
 */
public class WaveletBench {
	public static void main(String[] a) throws Exception {
		int k1 = Integer.parseInt(a[2]), k2 = Integer.parseInt(a[3]), threads = Integer.parseInt(a[6]);
		boolean average = a[4].equals("1"), f32 = a[5].equals("1");
		long t0 = System.nanoTime();
		ImagePlus imp = IJ.openImage(a[0]);
		long t1 = System.nanoTime();
		ExecutorService pool = Wavelet_A_Trous.newPool(threads);
		ImagePlus out = Wavelet_A_Trous.filter(imp, k1, k2, average, f32, pool, threads);
		long t2 = System.nanoTime();
		pool.shutdown();
		if (!IJ.saveAsTiff(out, a[1]))
			throw new IllegalStateException("could not save " + a[1]);
		long t3 = System.nanoTime();
		System.out.printf("planes %d  %dx%d  C%d Z%d T%d  open %.2f s  filter %.2f s  save %.2f s%n", imp.getStackSize(),
			imp.getWidth(), imp.getHeight(), out.getNChannels(), out.getNSlices(), out.getNFrames(),
			(t1 - t0) / 1e9, (t2 - t1) / 1e9, (t3 - t2) / 1e9);
		System.exit(0);
	}
}
