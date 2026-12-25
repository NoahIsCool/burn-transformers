# Shared environment of the CUDA validation jobs; every job script sources it.
#
# A campaign validates one commit. Its job folder ($JOBS, named like
# shortfalls-<commit>) holds these scripts and a file `commit`; everything else
# is derived from that name, so one set of scripts serves every commit:
#
#   $V/src/<campaign>      clean checkout of the commit (a worktree of src/shortfalls.git)
#   $V/bin/<campaign>      the test binaries, copied out of Cargo's target directory
#   $V/logs/<campaign>     one folder per job, one log per step
#   $V/target/shortfalls   Cargo's target directory, shared by all campaigns
#
# Nothing is written to $HOME, whose quota is 10 GB: rustup, Cargo, XDG caches
# and the NVIDIA driver's program cache all point elsewhere. TMPDIR stays the
# node-local folder that the scheduler creates and removes, because two unit
# tests list a directory exactly and NFS leaves `.nfs*` entries in it.

V=${VALIDATION_ROOT:?set VALIDATION_ROOT to the folder with models/, references/, rustup/ and cargo/}
JOBS=${VALIDATION_JOBS:?set VALIDATION_JOBS to the campaign\'s job folder}
CAMPAIGN=$(basename "$JOBS")
COMMIT=$(cat "$JOBS/commit")
SRC=$V/src/$CAMPAIGN
BIN=$V/bin/$CAMPAIGN
LOGS=$V/logs/$CAMPAIGN
M=$V/models
R=$V/references
TOOLCHAIN=${VALIDATION_TOOLCHAIN:-1.99.1}
# The llama.cpp source ($V/src) and build ($V/bin) of the side-by-side speed runs.
LLAMA_CPP=${VALIDATION_LLAMA_CPP:-llama.cpp-f863e43}
# PyTorch with CUDA and Transformers, for the population study and the GGUF conversion.
PYTHON_ML=${VALIDATION_PYTHON:-/share/pkg.8/academic-ml/fall-2026/install/fall-2026-pyt/bin/python}

export TMPDIR=${TMPDIR:-$V/tmp/manual}
export RUSTUP_HOME=$V/rustup
export CARGO_HOME=$V/cargo
# ~/.cargo/bin holds only the rustup proxies, which honor RUSTUP_HOME and CARGO_HOME.
export PATH=$CARGO_HOME/bin:$HOME/.cargo/bin:$PATH
export CARGO_TARGET_DIR=$V/target/shortfalls
export CARGO_BUILD_JOBS=${NSLOTS:-1}
export RAYON_NUM_THREADS=${NSLOTS:-1}
export CARGO_TERM_COLOR=never
export RUST_BACKTRACE=1
export XDG_CACHE_HOME=$TMPDIR/xdg-cache
export CUDA_CACHE_PATH=$TMPDIR/nv-compute-cache
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$LOGS" "$BIN"

CUDA_MODULE=${CUDA_MODULE:-cuda/12.8}
module load "$CUDA_MODULE"
# cubecl-cuda compiles kernels at run time with NVRTC against $CUDA_PATH/include.
export CUDA_PATH=${CUDA_PATH:-$SCC_CUDA_DIR}
export CUDA_HOME=${CUDA_HOME:-$CUDA_PATH}
