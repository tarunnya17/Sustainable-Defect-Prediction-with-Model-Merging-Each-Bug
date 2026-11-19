#!/usr/bin/env bash
# The whole pipeline, one stage after another on ONE free GPU (shared lab machine):
#   0 energy_check   1 prepare_data   2 make_base   3 train spec_a, spec_b, joint   4 merge (mergekit)
#   5 evaluate   6 report   7 energy_bench (only with BENCH=1)
# Stages 1-2 are skipped when their outputs exist (data/pilot.parquet, models/base/).
#
# Specialists are one-vs-rest: each learns only "is this bug my class?" (see src/train.py).
# Every stage measures its energy with CodeCarbon (src/common.py `measured`; reports/energy_plan.md).
#
# Usage:  bash src/run_pilot.sh                         new run folder runs/<YYYY-MM-DD_HH-MM-SS>_ovr/
#         NEG_RATIO=2 ...                               'not mine' rows per own-class row (default 1;
#                                                       folder suffix _ovr_n2 when not 1)
#         SEED=43 ...                                   training seed (default 42; suffix _s43 when not 42);
#                                                       the order of the three trainings rotates with it
#         BENCH=1 ...                                   add stage 7, the inference energy benchmark
#         SMOKE=1 bash src/run_pilot.sh                 tiny end-to-end check (folder suffix _smoke)
#         RUN=runs/<time> FROM=4 bash src/run_pilot.sh  finish an existing run from stage 4
#         GPU=2 ...                                     force a GPU (default: most free memory, at least
#                                                       MIN_FREE=20000 MiB; the GPUs are shared)
#         INPUT=buggy ...                               buggy-side-only input (default edit)
#         CC_COUNTRY=CAN CC_REGION=saskatchewan ...     location for the carbon intensity (these are the defaults)
#         PAUSE=60 ...                                  seconds between stages (default 60; smoke 0)
#         K=3 SOURCE_RUN=runs/<k2 run> ...              k = 3, overlapped setting (folder suffix _ovr_k3): adopt
#                                                       Specialists A and B from the k = 2 run of the same seed,
#                                                       train Specialist C and the 4-class joint model
#         K=3 DISJOINT=1 SOURCE_RUN=runs/<k3 run> ...   k = 3, disjoint setting (suffix _ovr_k3_dis): train A and B
#                                                       without any C row, adopt C and joint from the overlapped run
#                                                       (reports/k3_settings_rationale.md)
# A run that is not a smoke run refuses to start while src/ or requirements*.txt has uncommitted changes,
# so every measured result can be traced to a commit (recorded in results/machine.json).
# HOME is set to .cache/home and PATH loses its /student entries, so a long run never reads the
# Kerberos-protected /student (checked with strace on soarserver-5, 2026-11-05).
# Detached:  setsid nohup bash src/run_pilot.sh > /dev/null 2>&1 &   (log: <run>/logs/pipeline.log)
# Stop:      kill -- -$(cat <run>/pipeline.pid)   (the file holds the process group, so this also
#            stops a chained launch such as  bash -c 'bash src/run_pilot.sh && SEED=43 bash src/run_pilot.sh')
set -euo pipefail
cd "$(dirname "$0")/.."
export HOME="$PWD/.cache/home"; mkdir -p "$HOME"
PATH=$(tr ':' '\n' <<< "$PATH" | grep -v '^/student' | paste -sd:); export PATH   # e.g. /student/binfo/bin
PY=.venv/bin/python
FROM=${FROM:-0}
INPUT=${INPUT:-edit}
NEG_RATIO=${NEG_RATIO:-1}
SEED=${SEED:-42}
BENCH=${BENCH:-0}
K=${K:-2}; export K
DISJOINT=${DISJOINT:-0}
if [[ "$K" == 3 ]]; then
  [[ -n "${SOURCE_RUN:-}" && -d "${SOURCE_RUN:-}/models" ]] || { echo "K=3 needs SOURCE_RUN=<run with models/>"; exit 1; }
elif [[ "$K" != 2 || "$DISJOINT" != 0 ]]; then
  echo "K must be 2 or 3, and DISJOINT=1 needs K=3"; exit 1
fi
export CC_COUNTRY=${CC_COUNTRY:-CAN} CC_REGION=${CC_REGION:-saskatchewan}
SMOKE_FLAG=(); SUFFIX="_ovr"
[[ "$K" == 3 ]] && SUFFIX="${SUFFIX}_k3"
[[ "$DISJOINT" == 1 ]] && SUFFIX="${SUFFIX}_dis"
[[ "$NEG_RATIO" != 1 ]] && SUFFIX="${SUFFIX}_n${NEG_RATIO}"
[[ "$SEED" != 42 ]] && SUFFIX="${SUFFIX}_s${SEED}"
if [[ "${SMOKE:-0}" == 1 ]]; then SMOKE_FLAG=(--smoke); SUFFIX="${SUFFIX}_smoke"; PAUSE=${PAUSE:-0}; fi
PAUSE=${PAUSE:-60}
[[ "$INPUT" == buggy ]] && SUFFIX="${SUFFIX}_buggy"
if [[ "${SMOKE:-0}" != 1 && -n "$(git status --porcelain -- src requirements.txt requirements-lock.txt)" ]]; then
  echo "Uncommitted changes in src/ or requirements*.txt: commit them first, so the run can be traced to its code."
  exit 1
fi
RUN=${RUN:-runs/$(date +%Y-%m-%d_%H-%M-%S)$SUFFIX}
mkdir -p "$RUN/logs"
exec > >(tee -a "$RUN/logs/pipeline.log") 2>&1
ps -o pgid= -p $$ | tr -d ' ' > "$RUN/pipeline.pid"

if [[ -z "${GPU:-}" ]]; then  # shared GPUs: the one with the most free memory (then lowest load)
  MIN_FREE=${MIN_FREE:-20000}   # MiB; one run needs well under this
  read -r GPU FREE < <(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits \
                       | sort -t, -k2,2nr -k3,3n | head -1 | cut -d, -f1,2 | tr -d ',')
  if (( FREE < MIN_FREE )); then echo "No GPU with ${MIN_FREE} MiB free (best: GPU $GPU, ${FREE} MiB free)."; exit 1; fi
fi
# PCI_BUS_ID: CUDA numbers the GPUs like nvidia-smi and NVML do, so CodeCarbon measures the GPU we train on.
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
echo "$(date '+%F %T')  run $RUN  host $(hostname)  GPU $GPU  input $INPUT  neg ratio $NEG_RATIO  seed $SEED" \
     " bench $BENCH  K $K  disjoint $DISJOINT  source ${SOURCE_RUN:-–}  from stage $FROM ${SMOKE_FLAG[*]}"

STARTED=0
stage() {  # stage <number> <name> <command...>; output goes to <run>/logs/<name>.log
  local n=$1 name=$2; shift 2
  (( n < FROM )) && return 0
  (( STARTED )) && sleep "$PAUSE"   # pause between stages, so one stage's heat and power don't spill into the next
  STARTED=1
  echo "$(date '+%F %T')  stage $n: $name"
  "$@" > "$RUN/logs/$name.log" 2>&1 || { echo "FAILED: $name, see $RUN/logs/$name.log"; exit 1; }
}

stage 0 energy_check $PY src/energy_check.py --run-dir "$RUN" --seed "$SEED" "${SMOKE_FLAG[@]}"
(( 0 >= FROM )) && { grep -E "^  (GPU|CPU|RAM|idle)" "$RUN/logs/energy_check.log" || true; }
[[ -f data/pilot.parquet ]] || stage 1 prepare_data $PY src/prepare_data.py
[[ -f models/base/model.safetensors ]] || stage 2 make_base env K=2 $PY src/make_base.py
if [[ "$K" == 3 ]]; then
  [[ -f models/base_k3/model.safetensors ]] || stage 2 make_base_k3 $PY src/make_base.py --k3
fi
TRAIN_FLAGS=(--run-dir "$RUN" --input "$INPUT" --neg-ratio "$NEG_RATIO" --seed "$SEED" "${SMOKE_FLAG[@]}")
if [[ "$K" == 2 ]]; then
  ADOPT=(); ORDER=(spec_a spec_b joint); EXTRA=()
elif [[ "$DISJOINT" == 1 ]]; then
  ADOPT=(spec_c joint); ORDER=(spec_a spec_b); EXTRA=(--disjoint)
else
  ADOPT=(spec_a spec_b); ORDER=(spec_c joint); EXTRA=()
fi
for m in "${ADOPT[@]}"; do                    # copy a model in (cheap; not part of any route)
  stage 3 "adopt_$m" $PY src/train.py --model "$m" --adopt "$SOURCE_RUN" "${TRAIN_FLAGS[@]}"
  (( 3 >= FROM )) && grep "adopted" "$RUN/logs/adopt_$m.log"
done
N=${#ORDER[@]}
R=$(( ((SEED - 42) % N + N) % N ))          # k = 2, seed 42: A, B, joint; 43: B, joint, A; 44: joint, A, B
for m in "${ORDER[@]:R}" "${ORDER[@]:0:R}"; do
  stage 3 "train_$m" $PY src/train.py --model "$m" "${TRAIN_FLAGS[@]}" "${EXTRA[@]}"
  (( 3 >= FROM )) && grep "best epoch\|claims\|C rows seen" "$RUN/logs/train_$m.log"
done
stage 4 merge $PY src/merge.py --run-dir "$RUN" "${SMOKE_FLAG[@]}"
(( 4 >= FROM )) && grep "chose" "$RUN/logs/merge.log"
stage 5 evaluate $PY src/evaluate.py --run-dir "$RUN" "${SMOKE_FLAG[@]}"
stage 6 report bash -c "$PY src/report.py --run-dir '$RUN' > '$RUN/summary.md'"
if [[ "$BENCH" == 1 ]]; then stage 7 energy_bench $PY src/energy_bench.py --run-dir "$RUN" "${SMOKE_FLAG[@]}"; fi
rm -rf "$RUN/scratch" "$RUN/checkpoints"
echo "$(date '+%F %T')  finished: tables in $RUN/summary.md"
