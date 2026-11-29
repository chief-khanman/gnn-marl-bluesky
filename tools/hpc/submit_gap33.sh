#!/usr/bin/env bash
# GAP-33 run round on ISU Nova (docs/plans/GAP-33_shared_sensor_attention_agent.md §4). Usage: submit_gap33.sh <TAG>
#   submit_gap33.sh Nov28                              all 21 tasks and the watchdog
#   SUFFIX=VDN TASKS=2 submit_gap33.sh Nov28           one task again, into the same folder (the watchdog does this;
#                                                      run_task.sh then skips, resumes or restarts as needed)
#   MEM_GB=16 ...                                      memory override for a resubmission after OUT_OF_MEMORY
#   ONLY_TASKS="7 19" EXTRA_TRAIN_ARGS="..." EXP=...   used by the kill test only
# Run it from the dedicated clone and do not edit that clone until every task has finished.
set -euo pipefail
EXP=${EXP:-/work/flemingc/akhan1/gnn_marl_experiments}; TAG=${1:?give a date tag, e.g. Nov28}
CLONE="${GAP33_CLONE:-/work/flemingc/akhan1/gnn_marl_gap33}"
cd "$CLONE"
# shellcheck source=tools/hpc/gap33_tasks.sh
source tools/hpc/gap33_tasks.sh
WATCH=$EXP/${TAG}_GAP33_watch; mkdir -p "$WATCH"
sub() {  # sub <folder suffix> <array range>
  local s=$1 r=$2 d jid t best=0 mem flags
  d=$EXP/${TAG}_GAP33_$s; mkdir -p "$d/logs"
  [ "$s" = QMIX ] && best=1                       # QMIX finishes early: also evaluate the rule-chosen checkpoint
  best=${EVAL_BEST_ALL:-$best}
  mem=${MEM_GB:-$(gap33_base_mem_gb "$s")}
  if [ "$s" = QMIX ]; then flags="--cpus-per-task=2 --mem=${mem}G --time=24:00:00"
  else flags="--cpus-per-task=4 --mem=${mem}G --time=40:00:00"; fi
  # shellcheck disable=SC2086
  jid=$(sbatch --parsable --array="$r" --job-name="g33-$s" $flags \
    --export=ALL,RUNS_DIR="$d",MATRIX=tools/hpc/matrix_gap33.txt,EVAL_BEST=$best \
    --output="$d/logs/task_%a.log" --open-mode=append tools/hpc/train_array.sbatch ${EXTRA_TRAIN_ARGS:-})
  echo "$s $r job $jid"
  for t in $(gap33_expand "$r"); do
    echo "${jid}_$t" > "$WATCH/task_$t.job"
    echo "${jid}_$t $(date '+%F %T')" >> "$WATCH/task_$t.jobs"
  done
}
if [ -n "${SUFFIX:-}" ]; then sub "$SUFFIX" "${TASKS:?}"; exit 0; fi
if [ -n "${ONLY_TASKS:-}" ]; then
  for t in $ONLY_TASKS; do sub "$(gap33_suffix_of "$t")" "$t"; done
else
  sub VDN 1-3;   sub IQL 4-6;   sub QMIX 7-15
  sub ATT-VDN 16-18;   sub ATT-QMIX 19-21
fi
wid=$(sbatch --parsable --partition=nova --account=flemingc --cpus-per-task=1 --mem=1G --time=72:00:00 --requeue \
  --job-name=g33-watch --output="$EXP/${TAG}_GAP33_WATCH.slurm.log" --open-mode=append \
  --export=ALL,EXP="$EXP",GAP33_CLONE="$CLONE",WATCH_TASKS="${ONLY_TASKS:-}" tools/hpc/watch_gap33.sh "$TAG")
echo "watchdog job $wid"
echo "$wid" > "$WATCH/watchdog.job"
