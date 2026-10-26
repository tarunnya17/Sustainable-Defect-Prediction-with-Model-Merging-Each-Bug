#!/usr/bin/env bash
# The whole pipeline, one stage after another on ONE free GPU (shared lab machine):
#   1 prepare_data   2 make_base   3 train spec_a, spec_b, joint   4 merge (mergekit)   5 evaluate   6 report
# Stages 1-2 are skipped when their outputs exist (data/pilot.parquet, models/base/).
#
# Usage:  bash src/run_pilot.sh                         new run folder runs/<YYYY-MM-DD_HH-MM-SS>_k80/
#         KEY_SHARE=0.5 ...                             share of its own class each specialist gets
#                                                       (default 0.8; 0.5 = random halves, the control)
#         SMOKE=1 bash src/run_pilot.sh                 tiny end-to-end check (folder suffix _smoke)
#         RUN=runs/<time> FROM=4 bash src/run_pilot.sh  finish an existing run from stage 4
#         GPU=2 ...                                     force a GPU (default: least used, must be free)
#         INPUT=buggy ...                               buggy-side-only input (default edit)
# Detached:  setsid nohup bash src/run_pilot.sh > /dev/null 2>&1 &   (log: <run>/logs/pipeline.log)
# Stop:      kill -- -$(cat <run>/pipeline.pid)   (the file holds the process group, so this also
#            stops a chained launch such as  bash -c 'KEY_SHARE=0.8 bash src/run_pilot.sh && ...')
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
FROM=${FROM:-1}
INPUT=${INPUT:-edit}
KEY_SHARE=${KEY_SHARE:-0.8}
SMOKE_FLAG=(); SUFFIX="_k$(awk "BEGIN { printf \"%d\", $KEY_SHARE * 100 + 0.5 }")"
if [[ "${SMOKE:-0}" == 1 ]]; then SMOKE_FLAG=(--smoke); SUFFIX="${SUFFIX}_smoke"; fi
[[ "$INPUT" == buggy ]] && SUFFIX="${SUFFIX}_buggy"
RUN=${RUN:-runs/$(date +%Y-%m-%d_%H-%M-%S)$SUFFIX}
mkdir -p "$RUN/logs"
exec > >(tee -a "$RUN/logs/pipeline.log") 2>&1
ps -o pgid= -p $$ | tr -d ' ' > "$RUN/pipeline.pid"

if [[ -z "${GPU:-}" ]]; then
  read -r GPU USED < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
                       | sort -t, -k2 -n | head -1 | tr -d ',')
  if (( USED > 1000 )); then echo "No free GPU (least used GPU $GPU has ${USED} MiB in use)."; exit 1; fi
fi
export CUDA_VISIBLE_DEVICES=$GPU PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
echo "$(date '+%F %T')  run $RUN  GPU $GPU  input $INPUT  key share $KEY_SHARE  from stage $FROM ${SMOKE_FLAG[*]}"

stage() {  # stage <number> <name> <command...>; output goes to <run>/logs/<name>.log
  local n=$1 name=$2; shift 2
  (( n < FROM )) && return 0
  echo "$(date '+%F %T')  stage $n: $name"
  "$@" > "$RUN/logs/$name.log" 2>&1 || { echo "FAILED: $name, see $RUN/logs/$name.log"; exit 1; }
}

[[ -f data/pilot.parquet ]] || stage 1 prepare_data $PY src/prepare_data.py
[[ -f models/base/model.safetensors ]] || stage 2 make_base $PY src/make_base.py
for m in spec_a spec_b joint; do
  stage 3 "train_$m" $PY src/train.py --model "$m" --run-dir "$RUN" --input "$INPUT" --key-share "$KEY_SHARE" "${SMOKE_FLAG[@]}"
  (( 3 >= FROM )) && grep "best epoch" "$RUN/logs/train_$m.log"
done
stage 4 merge $PY src/merge.py --run-dir "$RUN" "${SMOKE_FLAG[@]}"
(( 4 >= FROM )) && grep "chose" "$RUN/logs/merge.log"
stage 5 evaluate $PY src/evaluate.py --run-dir "$RUN" "${SMOKE_FLAG[@]}"
stage 6 report bash -c "$PY src/report.py --run-dir '$RUN' > '$RUN/summary.md'"
rm -rf "$RUN/scratch" "$RUN/checkpoints"
echo "$(date '+%F %T')  finished: tables in $RUN/summary.md"
