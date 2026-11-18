#!/usr/bin/env bash
# The measured k = 3 chain (soarserver-5): one overlapped run per seed (the seed-42 run also runs the
# inference benchmark), then one disjoint run per seed whose source is that seed's overlapped run.
# Each run is an ordinary src/run_pilot.sh run; this script only picks the folders and the sources.
#
# Usage:  setsid nohup bash src/run_k3.sh > .cache/k3_chain.log 2>&1 &
#         SEEDS="42" ...       only some seeds
#         SMOKE=1 K2_42=runs/<k2 smoke run> SEEDS=42 ...   the same chain as a smoke test
# Stop:   kill -- -$(cat <any run of the chain>/pipeline.pid)   (all runs share the process group)
set -euo pipefail
cd "$(dirname "$0")/.."
SEEDS=${SEEDS:-"42 43 44"}
declare -A K2=([42]=${K2_42:-runs/2026-11-05_04-24-19_ovr} [43]=${K2_43:-runs/2026-11-05_06-46-59_ovr_s43}
               [44]=${K2_44:-runs/2026-11-05_08-28-23_ovr_s44})
SMOKE_SUFFIX=""; [[ "${SMOKE:-0}" == 1 ]] && SMOKE_SUFFIX="_smoke"

name() {  # name <seed> <tag>: a new run folder, named like run_pilot.sh would name it
  local seed_suffix=""
  if [[ "$1" != 42 ]]; then seed_suffix="_s$1"; fi
  echo "runs/$(date +%Y-%m-%d_%H-%M-%S)_ovr_$2${seed_suffix}${SMOKE_SUFFIX}"
}

declare -A OVL
for s in $SEEDS; do
  bench=0
  if [[ "$s" == 42 ]]; then bench=1; fi
  OVL[$s]=$(name "$s" k3)
  echo "$(date '+%F %T')  seed $s overlapped: ${OVL[$s]} (source ${K2[$s]}, bench $bench)"
  K=3 SEED="$s" BENCH="$bench" SOURCE_RUN="${K2[$s]}" RUN="${OVL[$s]}" bash src/run_pilot.sh
done
for s in $SEEDS; do
  r=$(name "$s" k3_dis)
  echo "$(date '+%F %T')  seed $s disjoint: $r (source ${OVL[$s]})"
  K=3 DISJOINT=1 SEED="$s" SOURCE_RUN="${OVL[$s]}" RUN="$r" bash src/run_pilot.sh
done
echo "$(date '+%F %T')  k = 3 chain finished"
