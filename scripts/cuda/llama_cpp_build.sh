#!/bin/bash -l
#$ -pe omp 16
#$ -l mem_per_core=4G
#$ -l avx2
#$ -l h_rt=03:00:00
#$ -j y
# CPU job (no GPU): builds llama.cpp's llama-bench and llama-quantize with CUDA, for the
# side-by-side speed runs of gpu.sh. Every option that could fetch something at build time is
# off. The C++ runtime is linked statically, because the GPU nodes' own one is older than this
# compiler's.
#
# This is needed once per cluster and llama.cpp version, and gpu.sh skips the llama.cpp steps
# without it. ROOT is VALIDATION_ROOT, and CAMPAIGN any folder that rerun.sh submit has made:
#
#   git -C <llama.cpp clone> archive --prefix=llama.cpp-f863e43/ f863e43 | ssh <host> tar -C ROOT/src -xf -
#   ssh <host> 'cd ROOT/jobs/CAMPAIGN && qsub -P <project> -o ROOT/logs \
#     -v VALIDATION_ROOT=ROOT,VALIDATION_JOBS=ROOT/jobs/CAMPAIGN llama_cpp_build.sh'
set -o pipefail
source "$VALIDATION_JOBS/env.sh"
module load gcc/12.2.0 cmake/3.31.7
S=$V/src/$LLAMA_CPP
B=$TMPDIR/llama-build
D=$V/bin/$LLAMA_CPP
echo "host=$(hostname) job=$JOB_ID start=$(date -Is) source=$S"
gcc --version | head -1; cmake --version | head -1; nvcc --version | tail -2
[ -f "$S/CMakeLists.txt" ] || { echo "ABORT no llama.cpp source at $S"; exit 12; }
cmake -S "$S" -B "$B" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=OFF \
  -DCMAKE_CUDA_ARCHITECTURES="80;89;90" -DGGML_CUDA_NCCL=OFF \
  -DCMAKE_EXE_LINKER_FLAGS="-static-libstdc++ -static-libgcc" \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CONNECT=OFF -DLLAMA_OPENSSL=OFF || exit 20
cmake --build "$B" --target llama-bench llama-quantize -j "$NSLOTS" || exit 21
mkdir -p "$D"
install -m 755 "$B/bin/llama-bench" "$B/bin/llama-quantize" "$D/" || exit 22
(cd "$D" && sha256sum llama-bench llama-quantize > sha256 && cat sha256)
echo "EXIT end=$(date -Is)"
