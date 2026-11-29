#!/usr/bin/env bash
# Train one line of tools/hpc/matrix.txt, then evaluate the result at every fleet size in both airspaces.
# Works on any machine; the Slurm script calls it with the array task id.
#   tools/hpc/run_task.sh <task-id> [extra train flags, e.g. --steps-per-size 1500]
# Goals: G05.4, G06.3, G06.4. Runbook: docs/RUNBOOK.md.
set -euo pipefail
cd "$(dirname "$0")/../.."
TASK_ID="$1"; shift
MATRIX="${MATRIX:-tools/hpc/matrix.txt}"   # e.g. MATRIX=tools/hpc/matrix_gap31.txt
LINE=$(grep -v '^#' "$MATRIX" | sed -n "${TASK_ID}p")
[ -n "$LINE" ] || { echo "no task ${TASK_ID} in ${MATRIX}" >&2; exit 2; }
read -r CONFIG TRAIN_N SEED <<<"$LINE"
export SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY="${PYTHON:-.venv/bin/python}"

# With RUNS_DIR in the environment (the Slurm launchers set it) the task is safe to run again for the same
# folder (GAP-26, plan GAP-33 §3.5 D4): markers $RUNS_DIR/task_<id>.run_dir and task_<id>.done.
#   run directory has final.pt            -> training is skipped
#   run directory has a complete resume save -> training continues from it
#   run directory has neither             -> it is moved to $RUNS_DIR/_abandoned/ and training starts fresh
# Without RUNS_DIR the behavior is the old one: train once, evaluate.
MARK=""; DONE=""
if [ -n "${RUNS_DIR:-}" ]; then MARK="$RUNS_DIR/task_${TASK_ID}.run_dir"; DONE="$RUNS_DIR/task_${TASK_ID}.done"; fi
MODE=fresh; RUN_DIR=""
if [ -n "$MARK" ] && [ -s "$MARK" ]; then
  RUN_DIR=$(cat "$MARK")
  if [ -f "$RUN_DIR/checkpoints/final.pt" ]; then
    MODE=skip
  elif "$PY" -m algorithms.gnn_qmix.resume --check "$RUN_DIR" > /dev/null 2>&1; then
    MODE=resume
  else
    if [ -d "$RUN_DIR" ]; then
      mkdir -p "$RUNS_DIR/_abandoned"
      mv "$RUN_DIR" "$RUNS_DIR/_abandoned/$(basename "$RUN_DIR")_$(date +%Y%m%d-%H%M%S)"
    fi
    rm -f "$MARK"; MODE=fresh; RUN_DIR=""
  fi
fi
echo "run_task: task ${TASK_ID} mode=${MODE}${RUN_DIR:+ run_dir=$RUN_DIR}"

if [ "$MODE" != skip ]; then
  LOG=$(mktemp 2> /dev/null || TMPDIR=/tmp mktemp)
  # the marker is written as soon as the training script prints its run directory
  if [ "$MODE" = resume ]; then
    "$PY" -m algorithms.gnn_qmix.train --resume-dir "$RUN_DIR" | tee "$LOG"
  else
    # shellcheck disable=SC2086
    "$PY" -m algorithms.gnn_qmix.train --config "$CONFIG" --train-n ${TRAIN_N//,/ } --seed "$SEED" "$@" \
      | tee "$LOG" \
      | awk -v mark="$MARK" '/^run_dir: / && mark != "" && !seen { print substr($0, 10) > mark; close(mark); seen = 1 } { print; fflush() }'
  fi
  RUN_DIR=$(grep '^run_dir: ' "$LOG" | head -1 | cut -d' ' -f2-)
  rm -f "$LOG"
fi

if [ ! -f "$RUN_DIR/eval_zero_shot.csv" ]; then
  "$PY" -m algorithms.gnn_qmix.evaluate --run-dir "$RUN_DIR" --eval-n 3 6 9 10 20 50 \
    --episodes "${EVAL_EPISODES:-100}" --num-envs "${EVAL_ENVS:-4}"
fi
# Runs that kept step checkpoints (checkpoint_every > 0, GAP-31): also evaluate the checkpoint chosen by the
# fixed rule of tools/select_checkpoint.py. eval_zero_shot.csv stays "final checkpoint". EVAL_BEST=0 skips it;
# it can be run later for any run directory.
if [ "${EVAL_BEST:-1}" != 0 ] && [ ! -f "$RUN_DIR/eval_zero_shot_best.csv" ] \
   && compgen -G "$RUN_DIR/checkpoints/step_*.pt" > /dev/null; then
  # shellcheck disable=SC2086
  BEST=$("$PY" tools/select_checkpoint.py --run-dir "$RUN_DIR" ${SELECT_ARGS:-})
  "$PY" -m algorithms.gnn_qmix.evaluate --run-dir "$RUN_DIR" --checkpoint "$BEST" --out eval_zero_shot_best.csv \
    --eval-n 3 6 9 10 20 50 --episodes "${EVAL_EPISODES:-100}" --num-envs "${EVAL_ENVS:-4}"
fi
# training and the evaluations are finished: the resume save is no longer needed
"$PY" -m algorithms.gnn_qmix.resume --clean "$RUN_DIR"
if [ -n "$DONE" ]; then date > "$DONE"; fi
