// @@WAVELET_ATROUS_RUST_START@@
macro "Wavelet a trous filter" {

// Wavelet a trous (discrete) bandpass filter using a Gaussian as wavelet.
// Rust parraleized port of the original ImageJ function by Fabrice Cordelières.
// https://github.com/fabricecordelieres/IJ_KymoToolBox/
// Copyright 2009-2026 by Emmanuel Derivery @DeriveryLab

// ---- Detect mode: file (image open) vs folder (no image open) ----
path       = getDirectory("plugins");
folderMode = (nImages == 0);

if (folderMode) {
    inputDir = getDirectory("Select folder containing TIFF files to process");
    if (inputDir == "") exit("No folder selected.");
    fileList = getFileList(inputDir);
    nTiff = 0;
    for (i = 0; i < fileList.length; i++) {
        flower = toLowerCase(fileList[i]);
        if ((endsWith(flower, ".tif") || endsWith(flower, ".tiff"))
            && !endsWith(flower, "_wavelet.tif")
            && !endsWith(flower, "_wavelet.tiff")) {
            nTiff++;
        }
    }
} else {
    if (getDirectory("image") == "")
        exit("Please save the image to disk before running this macro.");
    getDimensions(totwidth, totheight, nC, nZ, nT);
    imageDir  = getDirectory("image");
    imageName = getTitle();
}

// ---- Locate binary (plugins dir first, then server fallback) ----
os        = getInfo("os.name");
isWindows = startsWith(os, "Windows");

if (isWindows) {
    binaryName = "wavelet.exe";
    serverBin  = "Z:\\Image_processing_repo\\standalone\\RUST_wavelet\\wavelet.exe";
} else {
    binaryName = "wavelet";
    serverBin  = "/mnt/deriverylab_NAS/Image_processing_repo/standalone/RUST_wavelet/wavelet";
}

binary = path + binaryName;
if (File.exists(binary)) {
    binarySource = "Plugins folder:  " + binary;
} else if (File.exists(serverBin)) {
    binary = serverBin;
    binarySource = "Server (NAS):    " + serverBin;
} else {
    exit("wavelet binary not found in:\n  " + path +
         "\nor on server:\n  " + serverBin +
         "\nPlease install " + binaryName + " in your Fiji plugins folder.");
}

// ---- Default parameters ----
k1  = 1;
k2  = 8;
Av  = true;

Compilerarray = newArray("multiCPU", "monoCPU", "GPU");

Dialog.create("Wavelet a trous filter");
Dialog.addMessage("Filters the image with a Wavelet a trous (discrete) transform using a Gaussian as wavelet.");
Dialog.addMessage(" ");
Dialog.addMessage("Each copy of the image is convolved by a Gaussian of radius j pixels (scale j).");
Dialog.addMessage("The difference between successive smoothed images gives one wavelet plane.");
Dialog.addMessage("Selected planes are summed to produce the filtered image.");
Dialog.addMessage(" ");
Dialog.addMessage("RUST Binary: " + binarySource);
if (folderMode) {
    Dialog.addMessage("Files detected: " + nTiff + " TIFF file(s) to process in folder");
}
Dialog.addMessage(" ");
Dialog.addMessage("Successive wavelet planes to keep:");
Dialog.addNumber("First wavelet plane (k1)", k1);
Dialog.addNumber("Last  wavelet plane (k2)", k2);
Dialog.addCheckbox("Average output with source data?", Av);
Dialog.addCheckbox("Save as 32-bit float (default: 16-bit unsigned)?", false);
Dialog.addMessage("Processing:");
Dialog.addChoice("Computation", Compilerarray);
Dialog.show();

k1       = Dialog.getNumber();
k2       = Dialog.getNumber();
Av       = Dialog.getCheckbox();
save32   = Dialog.getCheckbox();
Compiler = Dialog.getChoice();

// ---- Build quoted shell command ----

if (folderMode) {
    // Batch mode: pass directory as --input.
    // Outputs written as {stem}_wavelet.tif next to each input file.
    // getDirectory() returns a trailing separator; strip it before quoting to
    // avoid cmd.exe treating \" as an escaped quote and eating the rest of the
    // command line into the path argument.
    inputDirQ = substring(inputDir, 0, lengthOf(inputDir) - 1);
    cmd = '"' + binary + '"';
    cmd = cmd + ' --input "' + inputDirQ + '"';
    cmd = cmd + ' --k1 ' + k1;
    cmd = cmd + ' --k2 ' + k2;
    // nC/nZ/nT not passed — read from each file's metadata
} else {
    // Single-file mode.
    dot = lastIndexOf(imageName, ".");
    if (dot >= 0) { stem = substring(imageName, 0, dot); }
    else          { stem = imageName; }
    inputPath  = imageDir + imageName;
    outputPath = imageDir + stem + "_wavelet.tif";

    cmd = '"' + binary + '"';
    cmd = cmd + ' --input "'  + inputPath  + '"';
    cmd = cmd + ' --output "' + outputPath + '"';
    cmd = cmd + ' --k1 ' + k1;
    cmd = cmd + ' --k2 ' + k2;
    cmd = cmd + ' --nC ' + nC;
    cmd = cmd + ' --nZ ' + nZ;
    cmd = cmd + ' --nT ' + nT;
}

if (Av) {
    cmd = cmd + ' --average';
}

if (save32) {
    cmd = cmd + ' --f32';
}

if (Compiler == "monoCPU") {
    cmd = cmd + ' --threads 1';
} else if (Compiler == "multiCPU") {
    cmd = cmd + ' --threads 0';
} else {
    cmd = cmd + ' --gpu';
}

if (isWindows) {
    exec("cmd", "/c", cmd);
} else {
    exec("bash", "-c", cmd);
}

// ---- Post-processing ----
if (folderMode) {
    showMessage("Wavelet filter complete",
        "All TIFF files in:\n" + inputDir +
        "\nhave been processed.\n" +
        "Results saved as *_wavelet.tif in the same folder.");
} else {
    open(outputPath);
}

}
// @@WAVELET_ATROUS_RUST_END@@
