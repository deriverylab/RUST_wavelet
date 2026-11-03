#!/bin/sh
# Builds Wavelet_A_Trous.jar (Java 8 bytecode) against the lab Fiji's ImageJ jar, plus the
# test harness (test/WaveletBench.java) into build/test-classes (not in the jar).
#   ./build.sh [path/to/Fiji.app]
# build_all.bat does the same for deployment (JDK on PATH).
set -e
cd "$(dirname "$0")"
FIJI=${1:-"/c/Users/User/OneDrive - MRC Laboratory of Molecular Biology/programmes/Lab_common/Fiji@deriverylab"}
JDK_BIN=${JDK_BIN:-"/c/Program Files/Eclipse Adoptium/jdk-8.0.504.1-hotspot/bin"}
IJ_JAR="$(cygpath -w "$FIJI/jars/ij-1.54p.jar")"
rm -rf build
mkdir -p build/classes build/test-classes
"$JDK_BIN/javac" -source 8 -target 8 -encoding UTF-8 -Xlint:-options -cp "$IJ_JAR" -d build/classes $(find src -name '*.java')
cp plugins.config build/classes/
"$JDK_BIN/jar" cf Wavelet_A_Trous.jar -C build/classes .
"$JDK_BIN/javac" -source 8 -target 8 -encoding UTF-8 -Xlint:-options -cp "$IJ_JAR;build/classes" -d build/test-classes test/WaveletBench.java
echo "built Wavelet_A_Trous.jar"
