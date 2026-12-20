#!/usr/bin/env bash
# Runs the k-omega SST validation cases (FEA-FLUID-TURBULENCE-001): the pipe friction sweep
# at Re 5 000, 10 000, 20 000 and 50 000, the backward-facing step and the laminar limit.
# Each case is its own ignored test, run as its own process at the same time; logs go to
# $LOG_DIR/<case>.log and the script fails if any case fails.
#
#   scripts/qualification/turbulence-validation.sh [case ...]
#
# Cases: pipe_friction_re_5000 pipe_friction_re_10000 pipe_friction_re_20000
#        pipe_friction_re_50000 backward_facing_step laminar_limit_re_40 (default: all).
# Environment: CARGO_TARGET_DIR (shared build), LOG_DIR (default target/turbulence-validation),
# CASE_TIMEOUT (default 3h), TURBULENCE_THREADS per case (default: cores / cases).
set -euo pipefail
cd "$(dirname "$0")/../.."
cases=("$@")
if [ ${#cases[@]} -eq 0 ]; then
  cases=(pipe_friction_re_5000 pipe_friction_re_10000 pipe_friction_re_20000
         pipe_friction_re_50000 backward_facing_step laminar_limit_re_40)
fi
log_dir=${LOG_DIR:-target/turbulence-validation}
mkdir -p "$log_dir"
cargo test --release -p runmat-analysis-fea --lib --no-run
threads=${TURBULENCE_THREADS:-$(( $(nproc) / ${#cases[@]} ))}
[ "$threads" -ge 1 ] || threads=1
pids=()
for case in "${cases[@]}"; do
  TURBULENCE_THREADS=$threads timeout "${CASE_TIMEOUT:-3h}" \
    cargo test --release -p runmat-analysis-fea --lib -- --ignored --exact --nocapture \
    "physics::cfd::canonical::turbulence::$( [ "$case" = backward_facing_step ] \
      && echo step_tests::backward_facing_step_reattaches_at_driver_seegmiller_length \
      || echo "tests::$case" )" > "$log_dir/$case.log" 2>&1 &
  pids+=($!)
done
status=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then
    echo "pass ${cases[$i]}"
  else
    echo "FAIL ${cases[$i]}"; status=1
  fi
  grep -E "^(pipe Re|backward-facing step|laminar limit)" "$log_dir/${cases[$i]}.log" || true
done
exit $status
