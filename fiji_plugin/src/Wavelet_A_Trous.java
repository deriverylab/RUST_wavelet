import ij.CompositeImage;
import ij.IJ;
import ij.ImagePlus;
import ij.ImageStack;
import ij.Macro;
import ij.Prefs;
import ij.WindowManager;
import ij.gui.GenericDialog;
import ij.measure.Calibration;
import ij.plugin.PlugIn;
import ij.process.FloatProcessor;
import ij.process.ImageProcessor;
import ij.process.LUT;
import ij.process.ShortProcessor;

import java.io.File;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.ThreadFactory;

import wavelet.WaveletFilter;

/**
 * Process/Filters/Wavelet a trous filter...: wavelet a trous (discrete) band-pass filter with a
 * Gaussian wavelet. Port of RUST_wavelet's CPU path (itself a port of the MATLAB Wavelet_filter_func,
 * after Fabrice Cordelieres' ImageJ function in IJ_KymoToolBox); replaces the StartupMacros macro
 * that ran the wavelet binary. CPU only, on the threads set in Edit > Options > Memory & Threads.
 * <p>
 * Image open: filters every plane of it, as it is in memory, into a new image {title}_wavelet.tif
 * (same dimensions, calibration and LUTs; display range 0..max per channel). No image open: filters
 * every TIFF of a folder into {name}_wavelet.tif next to it, skipping *_wavelet.tif, as the binary's
 * folder mode does. Esc cancels.
 * <p>
 * Macro: run("Wavelet a trous filter...", "k1=1 k2=8 average") (+ " f32" for 32-bit output,
 * + " folder=[path]" with no image open).
 */
public class Wavelet_A_Trous implements PlugIn {
	private static final String TITLE = "Wavelet a trous filter";
	private static int k1 = 1, k2 = 8;
	private static boolean average = true, f32 = false;
	private static String folder = "";

	public void run(String arg) {
		ImagePlus imp = WindowManager.getCurrentImage();
		if (imp != null && imp.getType() == ImagePlus.COLOR_RGB) {
			IJ.error(TITLE, "RGB images are not supported: split the channels first (Image > Color > Split Channels).");
			return;
		}
		boolean folderMode = imp == null;

		GenericDialog gd = new GenericDialog(TITLE);
		gd.addMessage("Filters the image with a wavelet a trous (discrete) transform using a Gaussian as wavelet.\n"
			+ "Each copy of the image is convolved by a Gaussian of sigma j pixels (scale j).\n"
			+ "The difference between successive smoothed images gives one wavelet plane.\n"
			+ "Selected planes are summed to produce the filtered image.");
		if (folderMode) {
			gd.addMessage("No image open: every TIFF in the folder is filtered into {name}_wavelet.tif next to it\n"
				+ "(files already ending in _wavelet are skipped).");
			gd.addDirectoryField("Folder", folder);
		} else {
			gd.addMessage("Image: " + imp.getTitle() + "  (" + imp.getStackSize() + " plane(s), filtered into a new image)");
		}
		gd.addMessage("Successive wavelet planes to keep:");
		gd.addNumericField("k1 (first wavelet plane)", k1, 0);
		gd.addNumericField("k2 (last wavelet plane)", k2, 0);
		gd.addCheckbox("Average output with source data", average);
		gd.addCheckbox("f32: save as 32-bit float (default: 16-bit unsigned)", f32);
		gd.showDialog();
		if (gd.wasCanceled())
			return;
		if (folderMode)
			folder = gd.getNextString().trim();
		double n1 = gd.getNextNumber(), n2 = gd.getNextNumber();
		average = gd.getNextBoolean();
		f32 = gd.getNextBoolean();
		if (gd.invalidNumber() || n1 < 1 || n2 < n1 || n1 != Math.floor(n1) || n2 != Math.floor(n2)) {
			IJ.error(TITLE, "k1 and k2 must be whole numbers with 1 <= k1 <= k2.");
			return;
		}
		k1 = (int) n1;
		k2 = (int) n2;

		int threads = Prefs.getThreads();
		ExecutorService pool = newPool(threads);
		IJ.resetEscape();
		try {
			if (folderMode) {
				runFolder(pool, threads);
			} else {
				ImagePlus out = filter(imp, k1, k2, average, f32, pool, threads);
				if (out == null)
					IJ.showStatus(TITLE + ": cancelled");
				else
					out.show();
			}
		} catch (InterruptedException e) {
			Thread.currentThread().interrupt();
		} finally {
			pool.shutdownNow();
			IJ.showProgress(1.0);
		}
	}

	private void runFolder(ExecutorService pool, int threads) throws InterruptedException {
		File dir = new File(folder);
		if (folder.isEmpty() || !dir.isDirectory()) {
			IJ.error(TITLE, "Not a folder: " + folder);
			return;
		}
		List<File> files = tiffs(dir);
		if (files.isEmpty()) {
			IJ.error(TITLE, "No TIFF files to filter in " + dir);
			return;
		}
		int done = 0;
		List<String> failed = new ArrayList<String>();
		for (int i = 0; i < files.size(); i++) {
			File f = files.get(i);
			IJ.showStatus(TITLE + ": file " + (i + 1) + "/" + files.size() + " " + f.getName());
			ImagePlus in = IJ.openImage(f.getPath());
			if (in == null || in.getType() == ImagePlus.COLOR_RGB) {
				failed.add(f.getName() + (in == null ? " (could not open)" : " (RGB)"));
				continue;
			}
			ImagePlus out = filter(in, k1, k2, average, f32, pool, threads);
			in.close();
			if (out == null) {
				IJ.showStatus(TITLE + ": cancelled after " + done + " file(s)");
				return;
			}
			String name = f.getName();
			File dst = new File(dir, name.substring(0, name.lastIndexOf('.')) + "_wavelet.tif");
			if (IJ.saveAsTiff(out, dst.getPath()))
				done++;
			else
				failed.add(f.getName() + " (could not save " + dst.getName() + ")");
			out.close();
		}
		String msg = done + " file(s) filtered into *_wavelet.tif in\n" + dir;
		if (!failed.isEmpty())
			msg += "\n\nNot filtered:\n" + String.join("\n", failed);
		IJ.showStatus(TITLE + ": " + done + " file(s) done");
		if (Macro.getOptions() == null)
			IJ.showMessage(TITLE, msg);
		else
			IJ.log(TITLE + ": " + msg);
	}

	/** The *.tif / *.tiff files of dir not ending in _wavelet, sorted by name (as the binary does). */
	static List<File> tiffs(File dir) {
		List<File> files = new ArrayList<File>();
		File[] all = dir.listFiles();
		if (all == null)
			return files;
		for (File f : all) {
			String name = f.getName(), lower = name.toLowerCase();
			int dot = name.lastIndexOf('.');
			if (f.isFile() && (lower.endsWith(".tif") || lower.endsWith(".tiff")) && !name.substring(0, dot).endsWith("_wavelet"))
				files.add(f);
		}
		Collections.sort(files);
		return files;
	}

	/**
	 * Filters every plane of imp into a new (not shown) image: 16-bit, or 32-bit float if f32, with
	 * the dimensions, calibration and channel LUTs of imp. Returns null if cancelled with Esc.
	 */
	public static ImagePlus filter(ImagePlus imp, int k1, int k2, boolean average, boolean f32,
		ExecutorService pool, int threads) throws InterruptedException
	{
		int w = imp.getWidth(), h = imp.getHeight(), n = imp.getStackSize(), nC = imp.getNChannels();
		ImageStack in = imp.getStack(), stack = new ImageStack(w, h);
		WaveletFilter wf = new WaveletFilter(w, h, k1, k2, average, pool, threads);
		float[] src = new float[w * h];
		double[] max = new double[nC];
		for (int i = 1; i <= n; i++) {
			if (IJ.escapePressed())
				return null;
			IJ.showProgress(i - 1, n);
			toFloat(in.getProcessor(i), src);
			float[] dst = new float[w * h];
			wf.filter(src, dst);
			int c = (i - 1) % nC;
			for (float v : dst)
				if (v > max[c])
					max[c] = v;
			stack.addSlice(in.getSliceLabel(i), f32 ? new FloatProcessor(w, h, dst) : toShort(dst, w, h));
		}
		IJ.showProgress(1.0);

		ImagePlus out = new ImagePlus(outputTitle(imp.getTitle()), stack);
		out.setDimensions(nC, imp.getNSlices(), imp.getNFrames());
		out.setOpenAsHyperStack(imp.isHyperStack());
		Calibration cal = imp.getCalibration().copy();
		cal.disableDensityCalibration();
		out.setCalibration(cal);
		if (nC > 1) {
			LUT[] luts = imp.isComposite() ? ((CompositeImage) imp).getLuts() : null;
			CompositeImage ci = new CompositeImage(out, imp.isComposite() ? ((CompositeImage) imp).getMode() : IJ.GRAYSCALE);
			for (int c = 0; c < nC; c++) {
				LUT lut = luts != null && c < luts.length ? (LUT) luts[c].clone() : ci.getChannelLut(c + 1);
				lut.min = 0;
				lut.max = max[c];
				ci.setChannelLut(lut, c + 1);
			}
			ci.setPosition(1, 1, 1);
			ci.setDisplayRange(0, max[0]);
			return ci;
		}
		out.getProcessor().setLut(imp.getProcessor().getLut());
		out.setDisplayRange(0, max[0]);
		return out;
	}

	/** {stem}_wavelet.tif for "{stem}.{ext}", else {title}_wavelet; made unique among open images. */
	static String outputTitle(String title) {
		String t = title.matches(".*\\.[A-Za-z0-9]{1,5}") ? title.substring(0, title.lastIndexOf('.')) + "_wavelet.tif" : title + "_wavelet";
		return WindowManager.makeUniqueName(t);
	}

	/** Raw pixel values (no calibration) of an 8-, 16- or 32-bit plane. */
	private static void toFloat(ImageProcessor ip, float[] dst) {
		Object px = ip.getPixels();
		if (px instanceof byte[]) {
			byte[] b = (byte[]) px;
			for (int i = 0; i < dst.length; i++)
				dst[i] = b[i] & 0xff;
		} else if (px instanceof short[]) {
			short[] s = (short[]) px;
			for (int i = 0; i < dst.length; i++)
				dst[i] = s[i] & 0xffff;
		} else if (px instanceof float[]) {
			System.arraycopy(px, 0, dst, 0, dst.length);
		} else {
			throw new IllegalArgumentException("unsupported pixel type (RGB?)");
		}
	}

	/** 16-bit plane, values (already clamped to [0, 65535]) rounded half up as the binary does. */
	private static ShortProcessor toShort(float[] v, int w, int h) {
		short[] s = new short[v.length];
		for (int i = 0; i < v.length; i++)
			s[i] = (short) Math.round(v[i]);
		return new ShortProcessor(w, h, s, null);
	}

	/** Daemon worker threads named Wavelet-n. */
	public static ExecutorService newPool(int threads) {
		return Executors.newFixedThreadPool(Math.max(1, threads), new ThreadFactory() {
			private int n;
			public synchronized Thread newThread(Runnable r) {
				Thread t = new Thread(r, "Wavelet-" + (++n));
				t.setDaemon(true);
				return t;
			}
		});
	}
}
