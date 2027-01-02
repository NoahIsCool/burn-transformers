# Step runner of the CUDA validation jobs (sourced after env.sh, inside an SGE job).
#
# Every step is one process with its own log in $OUT, a START and a STEP line in
# summary.txt, and a row in steps.tsv: label, exit code, wall seconds, the device's peak
# memory (nvidia-smi, sampled once a second while the process lives), and the test result.
# A step's exit code is recorded as it is; nothing here turns a failure into a pass.

OUT=$LOGS/$JOB_NAME.$JOB_ID
SUMMARY=$OUT/summary.txt
STEPS=$OUT/steps.tsv
STATUS=0
mkdir -p "$OUT"

# say <text>: one line in the summary.
say() { echo "$*" >> "$SUMMARY"; }

# header <job arguments>: records host, device and source; refuses a wrong or dirty source tree.
header() {
  local head dirty
  head=$(git -C "$SRC" rev-parse HEAD)
  dirty=$(($(git -C "$SRC" status --porcelain | wc -l)))
  {
    echo "host=$(hostname) job=$JOB_ID name=$JOB_NAME args=$* start=$(date -Is)"
    echo "campaign=$CAMPAIGN commit=$head dirty_entries=$dirty"
    echo "CUDA_MODULE=$CUDA_MODULE CUDA_PATH=$CUDA_PATH CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} NSLOTS=$NSLOTS TMPDIR=$TMPDIR"
    echo "GPU $(gpu_query index,name,compute_cap,driver_version,memory.total,power.limit)"
    nvidia-smi | sed -n 3p
    grep -m1 'model name' /proc/cpuinfo
    echo "load=$(cut -d' ' -f1-3 /proc/loadavg) cores=$(nproc --all)"
  } | tee -a "$SUMMARY"
  [ "$head" = "$COMMIT" ] || { say "ABORT source is $head, expected $COMMIT"; exit 13; }
  [ "$dirty" = 0 ] || { say "ABORT dirty source tree"; exit 14; }
  cd "$SRC" || exit 12
  printf 'label\trc\tsecs\tgpu_peak_mib\tresult\n' > "$STEPS"
  # Burn 0.21 multiplies F32 matrices through TF32 from compute capability 8.0 on.
  COMPUTE_CAPABILITY=$(gpu_query compute_cap)
  if [ "${COMPUTE_CAPABILITY%%.*}" -ge 8 ]; then TF32=1; else TF32=0; fi
}

# gpu_query <fields>: nvidia-smi values of the job's GPU.
gpu_query() {
  nvidia-smi --id="${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu="$1" --format=csv,noheader,nounits 2>/dev/null | head -1
}

# verify <binary>: compares $BIN/<binary> with its recorded SHA-256, once per job; aborts on a mismatch.
declare -A VERIFIED
verify() {
  local name=$1
  local expected actual
  [ -n "${VERIFIED[$name]}" ] && return 0
  expected=$(awk -v name="$name" '$2 == name {print $1}' "$JOBS/binaries.sha256")
  actual=$(sha256sum "$BIN/$name" 2>/dev/null | cut -d' ' -f1)
  if [ -z "$expected" ] || [ "$actual" != "$expected" ]; then
    say "ABORT binary $name sha256=$actual expected=$expected"; finish; exit 24
  fi
  say "BINARY $name sha256=$actual"
  VERIFIED[$name]=1
}

# has <binary>: whether this commit's build produced the binary.
has() { grep -q " $1\$" "$JOBS/binaries.sha256"; }

# gpu_peak <pid>: the largest memory.used (MiB) of the device while <pid> lives.
gpu_peak() {
  local pid=$1 peak=0 used
  while kill -0 "$pid" 2>/dev/null; do
    used=$(gpu_query memory.used)
    [[ $used =~ ^[0-9]+$ ]] && (( used > peak )) && peak=$used
    sleep 1
  done
  echo "$peak"
}

# Lines copied from a test log into the summary (never stack frames).
KEY_LINES='matrix products|max \|Δ\||mean \|Δ\||greedy|tie|bound|cached|decoded|consistency|refus|hazard|uncalibrated|non-finite|envelope|decisive|panicked|assert|loaded|chunk|window|rows|tolerance|overflow|declares|cosine|launches|tokens/s|BENCH|PROFILE|POPULATION|SUMMATION_ORDER|OFFICIAL|median|differ from|unit\(s\)|avg_ts|relative error|packed'

# execute <label> <timeout s> <command...>: one process, one step; the log already holds its head.
execute() {
  local label=$1 seconds=$2 log=$OUT/$1.log start pid rc peak secs result; shift 2
  start=$(date +%s)
  timeout --signal=KILL "$seconds" "$@" < /dev/null >> "$log" 2>&1 &
  pid=$!
  peak=$(gpu_peak $pid)
  wait $pid; rc=$?
  secs=$(( $(date +%s) - start ))
  result=$(grep -E '^test result' "$log" | tail -1)
  # A filter that matches nothing also exits 0; that is not a pass.
  if [ $rc -eq 0 ] && [[ "$result" == *" 0 passed; 0 failed"* ]]; then rc=95; result="NO TEST RAN: $result"; fi
  echo "== end $(date -Is) rc=$rc secs=$secs gpu_peak_mib=$peak" >> "$log"
  say "STEP $label rc=$rc secs=$secs gpu_peak_mib=$peak :: $result"
  printf '%s\t%s\t%s\t%s\t%s\n' "$label" "$rc" "$secs" "$peak" "$result" >> "$STEPS"
  grep -E "$KEY_LINES" "$log" | grep -vE '^\s+[0-9]+: |^\s+at |^== ' | cut -c1-600 | head -60 | sed 's/^/    /' >> "$SUMMARY"
  LAST_LOG=$log
  LAST_RC=$rc
  [ $rc -eq 0 ] || STATUS=30
  return $rc
}

# tool <label> <timeout s> <command...>: a step that is not one of the campaign's test binaries.
tool() {
  local label=$1 seconds=$2; shift 2
  { echo "== label $label"; echo "== command $*"; echo "== start $(date -Is) timeout ${seconds}s load $(cut -d' ' -f1-3 /proc/loadavg)"; } > "$OUT/$label.log"
  say "START $(date -Is) $label :: $*"
  execute "$label" "$seconds" "$@"
}

# run <label> <binary> <exact test name> <timeout s> [VAR=value ...]: one ignored test in its own process.
run() {
  local label=$1 name=$2 test=$3 seconds=$4 assign; shift 4
  verify "$name"
  {
    echo "== label $label"
    echo "== binary $name"
    echo "== args --ignored --exact $test --nocapture --test-threads 1"
    for assign in "$@"; do echo "== env $assign"; done
    echo "== start $(date -Is) timeout ${seconds}s load $(cut -d' ' -f1-3 /proc/loadavg)"
  } > "$OUT/$label.log"
  say "START $(date -Is) $label :: $name --ignored --exact $test :: $*"
  execute "$label" "$seconds" env "$@" "$BIN/$name" --ignored --exact "$test" --nocapture --test-threads 1
}

# finish: closes the summary and prints it to the job log.
finish() {
  say "EXIT status=$STATUS end=$(date -Is)"
  echo "=================== summary"; cat "$SUMMARY"
  echo "=================== steps"; cat "$STEPS"
}
