#!/bin/bash
# Validates one commit on the CUDA GPUs of an SGE cluster, from a local clone.
#
#   scripts/cuda/rerun.sh submit  [COMMIT]           ship the source, build, run every gate and benchmark
#   scripts/cuda/rerun.sh status  [COMMIT]           the queue and every finished step
#   scripts/cuda/rerun.sh collect [COMMIT] FOLDER    copy the campaign's scripts, logs and accounting
#                                                    into FOLDER/jobs and FOLDER/logs, for record.py
#   scripts/cuda/rerun.sh clean   [COMMIT]           remove checkout, binaries and build folder (keeps logs)
#
# COMMIT defaults to HEAD. Uncommitted changes are not shipped. Settings:
#
#   VALIDATION_HOST      ssh destination of the login node (required); must connect without a prompt
#   VALIDATION_ROOT      folder on the cluster that holds models/, references/, rustup/ and cargo/ (required)
#   VALIDATION_PROJECT   SGE project that is charged (required)
#   VALIDATION_GPU       GPU type of the two main lanes (default L40S; needs 48 GB for the 7-8B F32 gates)
#   VALIDATION_LANE1, VALIDATION_LANE2, VALIDATION_SPEED, VALIDATION_FULL_F32
#                        groups of gpu.sh for each job; an empty value skips the job
#   VALIDATION_EXTRA     groups of one more job on VALIDATION_GPU, none by default, such as
#                        "population:smollm-135m:f16 population:qwen3-4b:bf16"
#   VALIDATION_HOLD      job ids that must finish before the first GPU job starts
#   VALIDATION_CPU       extra qsub arguments of the build job. When the public CPU queues are closed,
#                        "-pe omp 8 -l mem_per_core=6G -l gpus=1 -l gpu_type=L40S" builds on a GPU node
#
# The jobs use at most two GPUs at once: lane 1 is followed by the F32 lane on a V100, which
# multiplies F32 matrices in F32, and then by the extra job; lane 2 is followed by the speed
# runs. `submit` refuses to start while other jobs of this user named tfm-cuda-* exist, unless
# VALIDATION_HOLD names what to wait for.
set -euo pipefail

usage() { sed -n '2,/^set /s/^# \{0,1\}//p' "$0"; exit 2; }

here=$(cd "$(dirname "$0")" && pwd)
command=${1:-}; shift || true
case $command in submit|status|collect|clean) ;; *) usage;; esac
host=${VALIDATION_HOST:?set VALIDATION_HOST to the login node}
root=${VALIDATION_ROOT:?set VALIDATION_ROOT to the validation folder on the cluster}

if [ "$command" = collect ]; then
  [ $# -ge 1 ] || usage
  destination=${*: -1}
  if [ $# -ge 2 ]; then commit=$1; else commit=HEAD; fi
else
  commit=${1:-HEAD}
fi
commit=$(git -C "$here" rev-parse --verify "$commit^{commit}")
campaign=shortfalls-${commit:0:8}
jobs=$root/jobs/$campaign
logs=$root/logs/$campaign

# remote <shell command>: runs it on the login node without ever prompting.
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$host" "$1"; }

# ship_source: moves the commit into the cluster's bare repository and checks it out.
ship_source() {
  local known bundle exclusions=() object
  remote "mkdir -p '$root/src' '$root/tmp' '$jobs' '$logs' && { [ -d '$root/src/shortfalls.git' ] || git init --quiet --bare '$root/src/shortfalls.git'; }"
  known=$(remote "git -C '$root/src/shortfalls.git' for-each-ref --format='%(objectname)'")
  if ! grep -qx "$commit" <<< "$known"; then
    for object in $known; do
      git -C "$here" cat-file -e "$object^{commit}" 2>/dev/null && exclusions+=("^$object")
    done
    bundle=$(mktemp)
    # A bundle needs a named reference; the temporary one is deleted again.
    git -C "$here" update-ref "refs/campaigns/$campaign" "$commit"
    git -C "$here" bundle create --quiet "$bundle" "refs/campaigns/$campaign" ${exclusions[@]+"${exclusions[@]}"}
    git -C "$here" update-ref -d "refs/campaigns/$campaign"
    scp -q "$bundle" "$host:$root/tmp/$campaign.bundle"
    rm -f "$bundle"
    remote "git -C '$root/src/shortfalls.git' fetch --quiet '$root/tmp/$campaign.bundle' 'refs/campaigns/$campaign:refs/campaigns/$campaign' && rm '$root/tmp/$campaign.bundle'"
  fi
  remote "[ -d '$root/src/$campaign' ] || git -C '$root/src/shortfalls.git' worktree add --quiet --detach '$root/src/$campaign' $commit"
}

# ship_crates: copies crate archives that the cluster's Cargo cache lacks.
ship_crates() {
  local folder registry=${CARGO_HOME:-$HOME/.cargo}/registry
  folder=$(mktemp -d)
  git -C "$here" show "$commit:Cargo.lock" > "$folder/Cargo.lock"
  remote "ls '$root'/cargo/registry/cache/index.crates.io-*/ 2>/dev/null || true" > "$folder/present"
  python3 "$here/crates.py" "$folder/Cargo.lock" "$folder/present" > "$folder/missing"
  echo "crate cache: $(grep -c '\.crate$' "$folder/missing" || true) archives to copy"
  if [ -s "$folder/missing" ]; then
    tar -C "$registry" -cf - -T "$folder/missing" | remote "mkdir -p '$root/cargo/registry' && tar -C '$root/cargo/registry' -xf -"
  fi
  rm -r "$folder"
}

# submit_job <name> <hold ids> <qsub arguments...>: prints the job id and records it.
submit_job() {
  local name=$1 hold=$2 id; shift 2
  id=$(remote "cd '$jobs' && qsub -terse -P '${VALIDATION_PROJECT:?set VALIDATION_PROJECT}' -N 'tfm-cuda-$name' ${hold:+-hold_jid $hold} -o '$logs' -v VALIDATION_ROOT='$root',VALIDATION_JOBS='$jobs' $*")
  remote "printf '%s\t%s\t%s\n' '$id' '$name' '$*' >> '$jobs/submitted.tsv'"
  echo "$id"
}

submit() {
  local gpu=${VALIDATION_GPU:-L40S} active build lane1 lane2 full speed extra
  local groups1=${VALIDATION_LANE1-"suites operations flan f32:smollm-135m half:smollm-135m:bf16 half:smollm-135m:f16 order:smollm-135m:f16 f32:qwen3-4b half:qwen3-4b:bf16 order:qwen3-4b:bf16 half:qwen3-4b:f16 f32:smollm3-3b half:smollm3-3b:bf16 half:smollm3-3b:f16 f32:qwen2-7b half:qwen2-7b:bf16 order:qwen2-7b:bf16 half:qwen2-7b:f16"}
  local groups2=${VALIDATION_LANE2-"qwen35 f32:gemma half:gemma:bf16 order:gemma:bf16 half:gemma:f16 f32:gpt-oss-1layer half:gpt-oss-1layer:bf16 f32:gpt-oss-4layer half:gpt-oss-4layer:bf16 half:gpt-oss-4layer:f16 f32:llama-3.1-8b half:llama-3.1-8b:bf16 half:llama-3.1-8b:f16 half:gpt-oss:bf16"}
  local groups_full=${VALIDATION_FULL_F32-"suites operations flan f32:smollm-135m half:smollm-135m:f16 f32:smollm3-3b f32:gpt-oss-1layer"}
  local groups_speed=${VALIDATION_SPEED-"speed:smollm-135m:f16 llama:smollm-135m:f16 speed:qwen3.5-0.8b:f16 llama:qwen3.5-0.8b:f16 speed:qwen3.5-0.8b:q4 llama:qwen3.5-0.8b:q4_0 speed:qwen3.5-0.8b:q8 llama:qwen3.5-0.8b:q8_0 speed:llama-3.1-8b:bf16 llama:llama-3.1-8b:bf16 profile:smollm-135m:f16 profile:qwen3.5-0.8b:f16 profile:llama-3.1-8b:bf16"}
  : "${VALIDATION_PROJECT:?set VALIDATION_PROJECT to the SGE project}"
  active=$(remote 'qstat -xml -u "$USER"' | grep -o '<JB_name>tfm-cuda-[^<]*' || true)
  if [ -n "$active" ] && [ -z "${VALIDATION_HOLD:-}" ]; then
    echo "jobs named tfm-cuda-* already exist; wait for them or set VALIDATION_HOLD:" >&2
    echo "$active" >&2
    exit 1
  fi
  ship_source
  ship_crates
  (cd "$here" && COPYFILE_DISABLE=1 tar --no-xattrs -cf - ./*.sh ./*.py) | remote "tar -C '$jobs' -xf - && echo $commit > '$jobs/commit'"
  # Command-line arguments override the script's own #$ lines.
  build=$(submit_job build '' "${VALIDATION_CPU:-} build.sh")
  echo "build $build"
  if [ -n "$groups1" ]; then
    lane1=$(submit_job lane1 "$build${VALIDATION_HOLD:+,$VALIDATION_HOLD}" "-l gpu_type=$gpu -l h_rt=06:00:00 gpu.sh $groups1"); echo "lane 1 $lane1"
  fi
  if [ -n "$groups2" ]; then
    lane2=$(submit_job lane2 "$build${VALIDATION_HOLD:+,$VALIDATION_HOLD}" "-l gpu_type=$gpu -l h_rt=06:00:00 gpu.sh $groups2"); echo "lane 2 $lane2"
  fi
  if [ -n "$groups_full" ]; then
    full=$(submit_job full-f32 "$build${VALIDATION_HOLD:+,$VALIDATION_HOLD}${lane1:+,$lane1}" "-l gpu_type=V100 -l h_rt=04:00:00 gpu.sh $groups_full"); echo "F32 lane $full"
  fi
  if [ -n "${VALIDATION_EXTRA:-}" ]; then
    extra=$(submit_job extra "$build${VALIDATION_HOLD:+,$VALIDATION_HOLD}${lane1:+,$lane1}${full:+,$full}" "-l gpu_type=$gpu -l h_rt=06:00:00 gpu.sh $VALIDATION_EXTRA"); echo "extra $extra"
  fi
  if [ -n "$groups_speed" ]; then
    speed=$(submit_job speed "$build${VALIDATION_HOLD:+,$VALIDATION_HOLD}${lane2:+,$lane2}" "-l gpu_type=$gpu -l h_rt=04:00:00 gpu.sh $groups_speed"); echo "speed $speed"
  fi
  remote 'qstat -u "$USER"'
}

status() {
  remote "qstat -u \"\$USER\"; for f in '$logs'/*/steps.tsv; do [ -f \"\$f\" ] || continue; echo \"== \$(basename \$(dirname \$f))\"; cut -f1-4 \"\$f\"; tail -1 \"\$(dirname \$f)/summary.txt\" | cut -c1-200; done"
}

collect() {
  mkdir -p "$destination/jobs" "$destination/logs"
  remote "cd '$jobs' && for id in \$(cut -f1 submitted.tsv 2>/dev/null); do qacct -j \$id 2>/dev/null; done > '$logs/qacct.txt'; true"
  remote "tar -C '$jobs' -czf - ." | tar -C "$destination/jobs" -xzf -
  # Cargo's own messages about the build are large and nothing reads them later.
  remote "tar -C '$logs' --exclude='build-*.json' -czf - ." | tar -C "$destination/logs" -xzf -
  echo "collected $campaign into $destination"
  echo "next: python3 $here/record.py --draft '$destination', complete its narrative.json, then record.py '$destination' > RECORD.json"
}

clean() {
  # The build folder is shared by all campaigns of these scripts; the logs and job scripts stay.
  remote "git -C '$root/src/shortfalls.git' worktree remove --force '$root/src/$campaign' 2>/dev/null; rm -rf '$root/bin/$campaign' '$root/target/shortfalls'; du -sh '$logs' '$jobs'"
}

"$command"
