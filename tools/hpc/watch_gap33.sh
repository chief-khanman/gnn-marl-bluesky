#!/usr/bin/env bash
# Watchdog of the GAP-33 round (plan §3.5 D5). Runs as its own small Slurm job, started by submit_gap33.sh.
# Every WATCH_INTERVAL seconds, for each task without a .done marker:
#   - its job is gone and accounting shows an end state -> resubmit that task into the same folder
#     (run_task.sh then skips finished parts or resumes from the last save)
#   - it is RUNNING but its log has not changed for WATCH_STALL_MIN minutes -> scancel, then resubmit
#   - at most WATCH_MAX_RESUB resubmissions per task; after that "NEEDS ATTENTION task <id>" and it is left alone
# Every action is appended to $EXP/<TAG>_GAP33_WATCH.log. When all tasks are done it writes
# $EXP/<TAG>_GAP33_FINAL_REPORT.md and exits. It never resubmits when Slurm cannot be queried.
set -uo pipefail
TAG=${1:?tag}
EXP=${EXP:-/work/flemingc/akhan1/gnn_marl_experiments}
CLONE=${GAP33_CLONE:-${SLURM_SUBMIT_DIR:-/work/flemingc/akhan1/gnn_marl_gap33}}
INTERVAL=${WATCH_INTERVAL:-600}; STALL_MIN=${WATCH_STALL_MIN:-120}; MAX_RESUB=${WATCH_MAX_RESUB:-3}
cd "$CLONE" || exit 1
# shellcheck source=tools/hpc/gap33_tasks.sh
source tools/hpc/gap33_tasks.sh
TASKS=${WATCH_TASKS:-$GAP33_ALL_TASKS}
W=$EXP/${TAG}_GAP33_watch; LOGF=$EXP/${TAG}_GAP33_WATCH.log; mkdir -p "$W"
log() { echo "$(date '+%F %T') $*" >> "$LOGF"; }
END_STATES="FAILED TIMEOUT NODE_FAIL OUT_OF_MEMORY PREEMPTED CANCELLED COMPLETED BOOT_FAIL DEADLINE"

resubmit() {  # resubmit <task> <old job> <old state>
  local t=$1 old=$2 state=$3 s n mem out
  s=$(gap33_suffix_of "$t")
  n=$(cat "$W/task_$t.resub" 2> /dev/null || echo 0)
  if [ "$n" -ge "$MAX_RESUB" ]; then
    log "NEEDS ATTENTION task $t ($s): $state after $n resubmissions, last job $old; not touched again"
    date > "$W/task_$t.attention"; return
  fi
  echo $((n + 1)) > "$W/task_$t.resub"
  mem=$(gap33_base_mem_gb "$s")
  if [ "$state" = OUT_OF_MEMORY ] || [ -f "$W/task_$t.oom" ]; then mem=$((mem * 2)); date > "$W/task_$t.oom"; fi
  out=$(  # a clean environment for sbatch: nothing of this watchdog job leaks into the task
    for v in $(compgen -e | grep -E '^(SLURM|SBATCH)_'); do unset "$v"; done
    SUFFIX=$s TASKS=$t MEM_GB=$mem EXP=$EXP GAP33_CLONE=$CLONE tools/hpc/submit_gap33.sh "$TAG" 2>&1)
  log "task $t ($s): old job ${old:-none} state ${state:-none} -> resubmission $((n + 1))/$MAX_RESUB with ${mem}G: $out"
}

log "watchdog started: job ${SLURM_JOB_ID:-local}, tasks: $TASKS, interval ${INTERVAL}s, stall ${STALL_MIN} min"
while true; do
  pending=0
  if queue=$(squeue -h -r -u "$USER" -o "%i %T" 2> /dev/null); then
    for t in $TASKS; do
      s=$(gap33_suffix_of "$t"); d=$EXP/${TAG}_GAP33_$s
      [ -f "$d/task_$t.done" ] && continue
      pending=$((pending + 1))
      [ -f "$W/task_$t.attention" ] && continue
      jid=$(cat "$W/task_$t.job" 2> /dev/null || true)
      st=""; [ -n "$jid" ] && st=$(awk -v j="$jid" '$1 == j { print $2; exit }' <<< "$queue")
      if [ -z "$st" ]; then
        if [ -n "$jid" ]; then   # not in the queue: act only when accounting shows that it has ended
          acct=$(sacct -j "$jid" -X -n -P --format=State 2> /dev/null | head -1 | awk '{ print $1 }')
          case " $END_STATES " in *" $acct "*) ;; *) continue ;; esac
          [ -f "$d/task_$t.done" ] && continue
        else
          acct=never-submitted
        fi
        resubmit "$t" "$jid" "$acct"
      elif [ "$st" = RUNNING ]; then
        f=$d/logs/task_$t.log
        if [ -f "$f" ]; then
          age=$(( ($(date +%s) - $(stat -c %Y "$f")) / 60 ))
          if [ "$age" -ge "$STALL_MIN" ]; then
            log "task $t ($s): job $jid RUNNING but its log is unchanged for $age min -> scancel"
            scancel "$jid"; sleep 30
            resubmit "$t" "$jid" STALLED
          fi
        fi
      fi
    done
  else
    pending=1; log "squeue failed; nothing done this round"
  fi
  [ "$pending" -eq 0 ] && break
  sleep "$INTERVAL"
done

JOBS=$(cat "$W"/task_*.jobs 2> /dev/null | awk '{ print $1 }' | paste -sd,)
{
  echo "# ${TAG} GAP-33 final report, written $(date)"
  echo; echo "## Every Slurm job of every task (a task with more than one line was resubmitted)"
  sacct -j "$JOBS" -X --format=JobID%16,JobName%14,State%14,ExitCode,Elapsed,Start,End,NodeList%16
  echo; echo "## Resumes per run directory (resume_log.json)"
  for f in "$EXP/${TAG}"_GAP33_*/*/resume_log.json; do [ -f "$f" ] && echo "$f: $(grep -c '"step"' "$f") resume(s), steps $(grep '"step"' "$f" | tr -dc '0-9\n' | paste -sd,)"; done
  echo; echo "## Run directories without eval_zero_shot.csv"
  for dd in "$EXP/${TAG}"_GAP33_*/*_nova/; do [ -f "$dd/eval_zero_shot.csv" ] || echo "$dd"; done
  echo; echo "## Abandoned run directories"
  ls -d "$EXP/${TAG}"_GAP33_*/_abandoned/* 2> /dev/null || echo none
  echo; echo "## Tasks needing attention"
  ls "$W"/task_*.attention 2> /dev/null || echo none
  echo; echo "## Peak memory per job"
  sacct -j "$JOBS" --format=JobID%20,MaxRSS,TotalCPU -n | grep batch
} > "$EXP/${TAG}_GAP33_FINAL_REPORT.md" 2>&1
log "all tasks done; wrote ${TAG}_GAP33_FINAL_REPORT.md"
