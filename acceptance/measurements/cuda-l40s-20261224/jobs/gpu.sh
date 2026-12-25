#!/bin/bash -l
#$ -P project
#$ -pe omp 8
#$ -l gpus=1
#$ -l mem_per_core=8G
#$ -j y
# GPU job: runs groups of steps in order, one process per test. rerun.sh submits it.
#
# Usage: qsub -N <name> -l gpu_type=<type> -l h_rt=<limit> -v VALIDATION_JOBS=<job folder> gpu.sh GROUP...
#   suites                       cuda:: tests of backend_parity and the tiny goldens, packed kernels
#   flan                         FLAN-T5-small release gate (refuses a TF32 device by design)
#   f32:<checkpoint>             real-checkpoint gate in F32
#   half:<checkpoint>:<dtype>    real-checkpoint gate in bf16 or f16
#   qwen35                       Qwen3.5-0.8B: official F16 gate, padding, Q8/Q4 conversion and execution
#   speed:<checkpoint>:<dtype>   prompt and decode speed (cuda_benchmarks), with a decode profile
#
# Checkpoints: smollm-135m qwen3-4b smollm3-3b qwen2-7b llama-3.1-8b gemma gpt-oss-1layer
# gpt-oss-4layer gpt-oss (the full model, half precision only).
#
# F32 on a TF32 device. From compute capability 8.0 on, Burn 0.21 rounds F32 matrix inputs to
# TF32, and the gates demand an explicit tolerance. The ones in tf32_tolerance() are twice the
# largest deviation that commit 6aafede showed on an L40S on October 19, 2026 (jobs 8184745 to
# 8184749), rounded up to a 1-2-5 step; for Gemma's long prompt to two digits, because its 1-2-5
# step (0.2) exceeds the 0.16 that the window check admits. They are fixed here, so a later
# commit is judged by them and does not derive its own. Below compute capability 8.0 no
# tolerance is set and the gates' F32 release defaults apply.
set -o pipefail
source "$VALIDATION_JOBS/env.sh"
source "$JOBS/lib.sh"
header "$@"

# tf32_tolerance <checkpoint>: prints the fixed TF32 tolerance assignments of a gate.
tf32_tolerance() {
  case $1 in
    smollm-135m)    echo TRANSFORMERS_LLAMA_FAMILY_TOLERANCE=0.2;;    # largest 0.0825357
    qwen3-4b)       echo TRANSFORMERS_LLAMA_FAMILY_TOLERANCE=0.1;;    # largest 0.0302181
    smollm3-3b)     echo TRANSFORMERS_LLAMA_FAMILY_TOLERANCE=0.2;;    # largest 0.0746193
    qwen2-7b)       echo TRANSFORMERS_LLAMA_FAMILY_TOLERANCE=1;;      # largest 0.273107
    llama-3.1-8b)   echo TRANSFORMERS_LLAMA_FAMILY_TOLERANCE=0.02;;   # largest 0.00902477
    gemma)          echo TRANSFORMERS_GEMMA_TOLERANCE=0.1 TRANSFORMERS_GEMMA_LONG_TOLERANCE=0.15;; # 0.0365648, 0.0738106
    gpt-oss-1layer) echo TRANSFORMERS_GPT_OSS_TOLERANCE=0.02 TRANSFORMERS_GPT_OSS_MEAN_TOLERANCE=0.002;; # 0.00910282, 0.000718801
    gpt-oss-4layer) echo TRANSFORMERS_GPT_OSS_TOLERANCE=0.1 TRANSFORMERS_GPT_OSS_MEAN_TOLERANCE=0.005;;  # 0.0250468, 0.00111317
  esac
}

# llama_paths <checkpoint>: sets dir, ref and truth (the F32 or F64 bundle and its decode rows).
llama_paths() {
  case $1 in
    smollm-135m)  dir=$M/SmolLM-135M-1d461723eec654e65efdc40cf49301c89c0c92f4; ref=$R/T9/SmolLM-135M-1d461723; truth=$ref-f32-cpu-eager;;
    qwen3-4b)     dir=$M/Qwen3-4B; ref=$R/T9/Qwen3-4B-531c80e2; truth=$ref-f32-cpu-eager;;
    smollm3-3b)   dir=$M/SmolLM3-3B; ref=$R/T9/SmolLM3-3B-1fa6fa28; truth=$ref-f32-cpu-eager;;
    qwen2-7b)     dir=$M/Qwen2-7B; ref=$R/T9/Qwen2-7B-453ed157-f64; truth=$ref-cpu-eager;;
    llama-3.1-8b) dir=$M/Llama-3.1-8B; ref=$R/T9/Llama-3.1-8B-d04e592b; truth=$ref-f32-cpu-eager;;
    *) return 1;;
  esac
}

# officials <bundle> <dtype>: the four official graph bundles of a dtype, separated as in PATH.
officials() { echo "$1-$2-cpu-eager-7a50e44:$1-$2-cpu-sdpa-7a50e44:$1-$2-mps-eager-7a50e44:$1-$2-mps-sdpa-7a50e44"; }

# greedy <label> <binary> <minimum variable> [VAR=value ...]: the cached greedy test; when it fails
# only for lack of decisive steps it runs again without the argmax floor, as the module docs say.
# Both runs are recorded, and only the second one's outcome counts for the job status.
greedy() {
  local label=$1 name=$2 variable=$3 before=$STATUS; shift 3
  run "$label" "$name" cuda::cuda_cached_greedy_matches_the_reference 5400 "$@" && return 0
  if grep -q 'decisive greedy tokens were compared (minimum' "$LAST_LOG"; then
    say "NOTE $label has too few decisive greedy steps for the argmax floor; running again with $variable=0"
    STATUS=$before
    run "$label-min0" "$name" cuda::cuda_cached_greedy_matches_the_reference 5400 "$@" "$variable=0"
  fi
}

# plan <binary> <pattern>: the binary's ignored tests that match, one per line.
plan() { "$BIN/$1" --list --ignored 2>/dev/null | sed -n 's/: test$//p' | grep "$2"; }

suites() {
  local name short test
  for name in main-backend_parity main-tiny_goldens_llama main-tiny_goldens_gemma main-tiny_goldens_gpt_oss; do
    verify "$name"; short=${name#main-}
    for test in $(plan "$name" '^cuda::'); do run "$short--${test#cuda::}" "$name" "$test" 3600; done
  done
  verify main-lib
  for test in $(plan main-lib cuda); do run "lib--${test//::/.}" main-lib "$test" 3600; done
  if has tracing-packed_cuda_kernels; then
    for test in $(plan tracing-packed_cuda_kernels .); do
      run "packed_cuda_kernels--$test" tracing-packed_cuda_kernels "$test" 1800
    done
  else say "SKIP packed_cuda_kernels: not in this commit"; fi
}

flan() {
  local before=$STATUS
  run flan-t5-small--release-gate flan-flan_t5_small flan_t5_small_cuda_matches_official_reference 1800 \
    TRANSFORMERS_FLAN_T5_SMALL_DIR="$M/flan-t5-small-0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab" \
    TRANSFORMERS_FLAN_T5_SMALL_REFERENCE_DIR="$R/acceptance/flan-t5-small-0fc9ddf7-reference.bundle"
  if [ $LAST_RC -ne 0 ] && [ $TF32 = 1 ] && grep -qi 'tf32' "$LAST_LOG"; then
    say "NOTE flan-t5-small refused the TF32 device, which is the gate's documented rule"
    STATUS=$before
  fi
}

# gate_f32 <checkpoint>
gate_f32() {
  local checkpoint=$1 name dir ref truth
  local -a env tolerance=()
  [ $TF32 = 1 ] && read -r -a tolerance <<< "$(tf32_tolerance "$checkpoint")"
  case $checkpoint in
    gemma)
      name=main-gemma_artifacts; ref=$R/T9/gemma-3-4b-it-093f9f38
      env=(TRANSFORMERS_GEMMA_DIR="$M/gemma-3-4b-it" TRANSFORMERS_GEMMA_REFERENCE_DIR="$ref" TRANSFORMERS_GEMMA_DECODE_TRUTH_DIR="$ref-f32-cpu-eager"
           TRANSFORMERS_GEMMA_LONG_REFERENCE_DIR="$ref-long" TRANSFORMERS_GEMMA_LONG_DECODE_TRUTH_DIR="$ref-long-f32-cpu-eager" "${tolerance[@]}")
      run gemma-f32--prompt $name cuda::cuda_prompt_logits_match_the_reference 5400 "${env[@]}"
      run gemma-f32--batched $name cuda::cuda_batched_prefill_matches_the_reference 5400 "${env[@]}"
      greedy gemma-f32--greedy $name TRANSFORMERS_GEMMA_MIN_GREEDY "${env[@]}"
      run gemma-f32--long-logits $name cuda::cuda_long_context_logits_cross_the_sliding_window 5400 "${env[@]}"
      run gemma-f32--long-cached $name cuda::cuda_long_context_cached_decode_wraps_the_rings 5400 "${env[@]}";;
    gpt-oss-1layer|gpt-oss-4layer)
      name=main-gpt_oss_artifacts
      env=(TRANSFORMERS_GPT_OSS_DIR="$M/gpt-oss-20b" "${tolerance[@]}"
           TRANSFORMERS_GPT_OSS_REFERENCE_DIR="$R/acceptance/gpt-oss-20b-6cee5e81-${checkpoint#gpt-oss-}-f32-reference.bundle")
      run "$checkpoint-f32--prompt" $name cuda::cuda_prompt_logits_match_the_reference 5400 "${env[@]}"
      run "$checkpoint-f32--batched" $name cuda::cuda_batched_prefill_matches_the_reference 5400 "${env[@]}"
      greedy "$checkpoint-f32--greedy" $name TRANSFORMERS_GPT_OSS_MIN_GREEDY "${env[@]}"
      run "$checkpoint-f32--long" $name cuda::cuda_cached_long_prompt_matches_the_reference 5400 "${env[@]}";;
    *)
      name=main-llama_family_artifacts
      llama_paths "$checkpoint" || { say "ABORT unknown checkpoint $checkpoint"; STATUS=2; return; }
      env=(TRANSFORMERS_LLAMA_FAMILY_DIR="$dir" TRANSFORMERS_LLAMA_FAMILY_REFERENCE_DIR="$ref" TRANSFORMERS_LLAMA_FAMILY_DECODE_TRUTH_DIR="$truth" "${tolerance[@]}")
      run "$checkpoint-f32--prompt" $name cuda::cuda_prompt_logits_match_the_reference 5400 "${env[@]}"
      run "$checkpoint-f32--batched" $name cuda::cuda_batched_prefill_matches_the_reference 5400 "${env[@]}"
      greedy "$checkpoint-f32--greedy" $name TRANSFORMERS_LLAMA_FAMILY_MIN_GREEDY "${env[@]}";;
  esac
}

# gate_half <checkpoint> <dtype>: judged by the official-graph envelope of RELEASE_GATES.md (gpt-oss: by its
# fixed half-precision bounds). The two bundle-only tests run first; they evaluate no Burn model.
gate_half() {
  local checkpoint=$1 dtype=$2 name dir ref truth label=$1-$2 before
  local -a env
  case $dtype in bf16|f16) ;; *) say "ABORT unknown dtype $dtype"; STATUS=2; return;; esac
  case $checkpoint in
    gemma)
      name=main-gemma_artifacts; ref=$R/T9/gemma-3-4b-it-093f9f38
      env=(TRANSFORMERS_GEMMA_DTYPE="$dtype" TRANSFORMERS_GEMMA_DIR="$M/gemma-3-4b-it" TRANSFORMERS_GEMMA_REFERENCE_DIR="$ref" TRANSFORMERS_GEMMA_DECODE_TRUTH_DIR="$ref-f32-cpu-eager"
           TRANSFORMERS_GEMMA_LONG_REFERENCE_DIR="$ref-long" TRANSFORMERS_GEMMA_LONG_DECODE_TRUTH_DIR="$ref-long-f32-cpu-eager")
      if [ "$dtype" = f16 ]; then
        # Gemma 3 declares F16 a range hazard: the run passes by verifying the loader's refusal.
        run gemma-f16--refusal $name cuda::cuda_prompt_logits_match_the_reference 1800 "${env[@]}"
        return
      fi
      env+=(TRANSFORMERS_GEMMA_OFFICIAL_DIRS="$(officials "$ref" "$dtype")" TRANSFORMERS_GEMMA_LONG_OFFICIAL_DIRS="$(officials "$ref-long" "$dtype")")
      run "$label--calibrate" $name official_graphs_calibrate_the_half_precision_envelope 1800 "${env[@]}"
      run "$label--leave-one-out" $name official_graphs_admit_each_other_leave_one_out 1800 "${env[@]}"
      run "$label--prompt" $name cuda::cuda_prompt_logits_match_the_reference 5400 "${env[@]}"
      run "$label--batched" $name cuda::cuda_batched_prefill_matches_the_reference 5400 "${env[@]}"
      greedy "$label--greedy" $name TRANSFORMERS_GEMMA_MIN_GREEDY "${env[@]}"
      run "$label--long-logits" $name cuda::cuda_long_context_logits_cross_the_sliding_window 5400 "${env[@]}"
      # No greedy step of the long prompt is decisive in half precision (RELEASE_GATES.md).
      run "$label--long-cached-min0" $name cuda::cuda_long_context_cached_decode_wraps_the_rings 5400 "${env[@]}" TRANSFORMERS_GEMMA_MIN_GREEDY=0;;
    gpt-oss|gpt-oss-1layer|gpt-oss-4layer)
      name=main-gpt_oss_artifacts; ref=f32
      env=(TRANSFORMERS_GPT_OSS_DTYPE="$dtype" TRANSFORMERS_GPT_OSS_DIR="$M/gpt-oss-20b")
      # The truncated bundles have no decisive half-precision greedy step.
      if [ "$checkpoint" != gpt-oss ]; then ref=${checkpoint#gpt-oss-}-f32; env+=(TRANSFORMERS_GPT_OSS_MIN_GREEDY=0); fi
      env+=(TRANSFORMERS_GPT_OSS_REFERENCE_DIR="$R/acceptance/gpt-oss-20b-6cee5e81-$ref-reference.bundle")
      run "$label--prompt" $name cuda::cuda_prompt_logits_match_the_reference 7200 "${env[@]}"
      run "$label--batched" $name cuda::cuda_batched_prefill_matches_the_reference 7200 "${env[@]}"
      run "$label--greedy" $name cuda::cuda_cached_greedy_matches_the_reference 7200 "${env[@]}"
      run "$label--long" $name cuda::cuda_cached_long_prompt_matches_the_reference 7200 "${env[@]}";;
    *)
      name=main-llama_family_artifacts
      llama_paths "$checkpoint" || { say "ABORT unknown checkpoint $checkpoint"; STATUS=2; return; }
      env=(TRANSFORMERS_LLAMA_FAMILY_DTYPE="$dtype" TRANSFORMERS_LLAMA_FAMILY_DIR="$dir" TRANSFORMERS_LLAMA_FAMILY_REFERENCE_DIR="$ref"
           TRANSFORMERS_LLAMA_FAMILY_DECODE_TRUTH_DIR="$truth" TRANSFORMERS_LLAMA_FAMILY_OFFICIAL_DIRS="$(officials "$ref" "$dtype")")
      if [ "$checkpoint:$dtype" = qwen2-7b:f16 ]; then
        # Two of Qwen2-7B's official F16 graphs overflow, so no envelope exists and the run must refuse.
        before=$STATUS
        run "$label--uncalibrated" $name cuda::cuda_prompt_logits_match_the_reference 1800 "${env[@]}"
        if [ $LAST_RC -ne 0 ] && grep -q uncalibrated "$LAST_LOG"; then
          say "NOTE $label is uncalibrated, as documented; no F16 claim is possible"; STATUS=$before
        fi
        return
      fi
      run "$label--calibrate" $name official_graphs_calibrate_the_half_precision_envelope 1800 "${env[@]}"
      run "$label--leave-one-out" $name official_graphs_admit_each_other_leave_one_out 1800 "${env[@]}"
      run "$label--prompt" $name cuda::cuda_prompt_logits_match_the_reference 5400 "${env[@]}"
      run "$label--batched" $name cuda::cuda_batched_prefill_matches_the_reference 5400 "${env[@]}"
      greedy "$label--greedy" $name TRANSFORMERS_LLAMA_FAMILY_MIN_GREEDY "${env[@]}";;
  esac
}

qwen35() {
  local test
  has main-qwen35_cuda || { say "SKIP qwen35: not in this commit"; return; }
  verify main-qwen35_cuda
  for test in $(plan main-qwen35_cuda cuda); do
    run "qwen3.5-0.8b--$test" main-qwen35_cuda "$test" 3600 \
      TRANSFORMERS_QWEN35_DIR="$M/qwen3.5-0.8b-2fc06364715b967f1860aea9cf38778875588b17" \
      TRANSFORMERS_QWEN35_REFERENCE_DIR="$R/acceptance"
  done
}

# speed <checkpoint> <dtype>
speed() {
  local dir ref truth
  has main-cuda_benchmarks || { say "SKIP speed: not in this commit"; return; }
  case $1 in
    qwen3.5-0.8b) dir=$M/qwen3.5-0.8b-2fc06364715b967f1860aea9cf38778875588b17;;
    *) llama_paths "$1" || { say "ABORT unknown checkpoint $1"; STATUS=2; return; };;
  esac
  run "speed--$1-$2" main-cuda_benchmarks generation_speed_on_cuda 3600 TRANSFORMERS_BENCHMARK_DIR="$dir" TRANSFORMERS_BENCHMARK_DTYPE="$2"
}

for group in "$@"; do
  IFS=: read -r kind first second <<< "$group"
  say "GROUP $group"
  case $kind in
    suites|flan|qwen35) "$kind";;
    f32) gate_f32 "$first";;
    half) gate_half "$first" "$second";;
    speed) speed "$first" "$second";;
    *) say "ABORT unknown group $group"; STATUS=2;;
  esac
done
finish
exit $STATUS
