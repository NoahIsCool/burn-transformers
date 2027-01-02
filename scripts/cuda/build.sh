#!/bin/bash -l
#$ -pe omp 16
#$ -l mem_per_core=4G
#$ -l h_rt=03:00:00
#$ -j y
# CPU job (no GPU): builds every test binary the GPU jobs run, copies them to $BIN with
# their SHA-256, and runs their ordinary (non-ignored) tests once on this x86-64 host.
# Meanwhile it hashes the checkpoints and reference manifests into $LOGS/identities.sha256.
#
# Usage: qsub -P <project> -v VALIDATION_JOBS=<job folder> build.sh [SET ...]
#   main     lib and integration tests, default features plus cuda,tokenizers,chat-templates
#   flan     flan_t5_small without Flex, as RELEASE_GATES.md builds the release gate
#   tracing  the packed-kernel gate, with Burn's tracing instrumentation compiled in
# Without arguments all sets that this commit has are built.
#
# The build is offline: rerun.sh copies any crate file the cluster lacks from the Cargo
# cache of the machine that submits, so a missing crate is an error here, not a download.
set -o pipefail
source "$VALIDATION_JOBS/env.sh"
SETS=("${@:-main}")
[ $# -eq 0 ] && SETS=(main flan tracing)
echo "host=$(hostname) job=$JOB_ID start=$(date -Is) slots=$NSLOTS sets=${SETS[*]}"
grep -m1 'model name' /proc/cpuinfo; free -g | sed -n 2p; df -h "$V" | tail -1
nvcc --version | tail -2
cargo +"$TOOLCHAIN" --version || exit 10
RUSTC_VERSION=$(rustc +"$TOOLCHAIN" --version) || exit 10

cd "$SRC" || exit 12
[ "$(git rev-parse HEAD)" = "$COMMIT" ] || { echo "ABORT source is $(git rev-parse HEAD), expected $COMMIT"; exit 13; }
[ -z "$(git status --porcelain)" ] || { echo "ABORT source tree is not clean"; git status --porcelain | head; exit 14; }
cargo +"$TOOLCHAIN" fetch --locked --offline --target x86_64-unknown-linux-gnu || exit 15

# identities: SHA-256 of every checkpoint file that a loader reads and of every reference
# manifest. A manifest holds the digests of its own logit files, which the gates verify when
# they read a bundle. The file system is the limit here, so it runs beside the compiler.
identities() {
  cd "$V" || return
  {
    find -L models -mindepth 2 -maxdepth 2 -type f \( -name '*.json' -o -name '*.safetensors' -o -name '*.jinja' -o -name '*.model' -o -name '*.txt' \)
    find -L references -mindepth 2 -maxdepth 3 -type f \( -name '*reference.json' -o -name 'selection.json' \)
  } | sort | tr '\n' '\0' | xargs -0 -n 1 -P 4 sha256sum | sort -k 2 > "$LOGS/identities.sha256"
}
identities & identities_pid=$!

# Every campaign compiles into the same folder. There Cargo gives this crate's library the same file
# name for each checkout and judges it by file times, so the library of another commit counts as
# current when it was built after this source was checked out. Hence this crate's own files are
# removed first; those of its dependencies stay.
crate=$(cargo +"$TOOLCHAIN" pkgid --locked --offline) || exit 16
cargo +"$TOOLCHAIN" clean --locked --offline --release -p "$crate" || exit 16

status=0
rm -f "$JOBS/build-failed"
# build <set> <cargo arguments...>: one `cargo test --no-run`, then copy its executables to $BIN.
# A failure is also written to $JOBS/build-failed, which keeps the GPU jobs from running.
build() {
  local set=$1 start json; shift
  json=$LOGS/build-$set.json
  start=$(date +%s)
  echo "BUILD $set :: cargo test --locked --offline --no-run --release $*"
  cargo +"$TOOLCHAIN" test --locked --offline --no-run --release "$@" \
    --message-format=json-render-diagnostics > "$json" || { status=21; echo "BUILD $set FAILED" | tee -a "$JOBS/build-failed"; }
  echo "BUILD $set secs=$(( $(date +%s) - start )) warnings=$(grep -c '"level":"warning"' "$json")"
  python3 -I "$JOBS/artifacts.py" "$json" | while IFS='=' read -r name exe; do
    install -m 755 "$exe" "$BIN/$set-$name"
  done
}
for set in "${SETS[@]}"; do
  case $set in
    main)
      targets=(--lib)
      for t in backend_parity tiny_goldens_llama tiny_goldens_gemma tiny_goldens_gpt_oss tiny_goldens_deepseek \
               tiny_goldens_fp8 serving_backends llama_family_artifacts gemma_artifacts gpt_oss_artifacts \
               flan_t5_small cuda_operations cuda_logits qwen35_cuda cuda_benchmarks; do
        [ -f "tests/$t.rs" ] && targets+=(--test "$t")
      done
      build main --features cuda,tokenizers,chat-templates,autodiff "${targets[@]}";;
    flan) build flan --no-default-features --features std,cuda,tokenizers --test flan_t5_small;;
    tracing)
      if [ -f tests/packed_cuda_kernels.rs ]; then
        build tracing --no-default-features --features std,cuda,burn/tracing --test packed_cuda_kernels
      else echo "SKIP tracing: this commit has no tests/packed_cuda_kernels.rs"; fi;;
    *) echo "unknown set $set"; status=2;;
  esac
done

{
  echo "# test executables of campaign $CAMPAIGN"
  echo "# commit=$COMMIT cargo_lock_sha256=$(sha256sum Cargo.lock | cut -d' ' -f1)"
  echo "# toolchain=$RUSTC_VERSION profile=release"
  echo "# built by job $JOB_ID on $(hostname) at $(date -Is); $CUDA_MODULE, nvcc $(nvcc --version | grep -o 'V[0-9.]*$')"
  (cd "$BIN" && for f in *; do [ -f "$f" ] && sha256sum "$f"; done)
} > "$JOBS/binaries.sha256"
cat "$JOBS/binaries.sha256"

# Ordinary tests of the same binaries: the CPU baseline of this host, and the ignored CUDA tests they declare.
cpu_status=0
for exe in "$BIN"/*; do
  name=$(basename "$exe")
  [ "${SETS[0]}" = main ] || [[ " ${SETS[*]} " == *" ${name%%-*} "* ]] || continue
  start=$(date +%s)
  "$exe" --test-threads "$NSLOTS" > "$LOGS/cpu-$name.log" 2>&1; rc=$?
  [ $rc -ne 0 ] && cpu_status=30
  echo "CPUTEST $name rc=$rc secs=$(( $(date +%s) - start )) :: $(grep -E '^test result' "$LOGS/cpu-$name.log" | tail -1)"
  grep -E '^test .* FAILED|panicked at' "$LOGS/cpu-$name.log" | head -10
  "$exe" --list --ignored 2>/dev/null | grep ': test$' | grep -i cuda | sed "s/^/IGNORED $name /"
done
[ $status -eq 0 ] && status=$cpu_status
wait "$identities_pid" || { echo "hashing the checkpoints failed"; status=22; }
echo "IDENTITIES files=$(wc -l < "$LOGS/identities.sha256") done=$(date -Is)"
du -sh "$CARGO_TARGET_DIR" "$BIN" 2>/dev/null; df -h "$V" | tail -1
echo "EXIT status=$status end=$(date -Is)"
exit $status
