# Sourced by submit_gap33.sh and watch_gap33.sh: which results folder a task of matrix_gap33.txt belongs to,
# and the Slurm resources of that folder (plan docs/plans/GAP-33_shared_sensor_attention_agent.md §4.2, §4.3).
GAP33_ALL_TASKS="1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21"
gap33_suffix_of() {  # task id -> folder suffix
  local t=$1
  if   [ "$t" -le 3 ];  then echo VDN
  elif [ "$t" -le 6 ];  then echo IQL
  elif [ "$t" -le 15 ]; then echo QMIX
  elif [ "$t" -le 18 ]; then echo ATT-VDN
  else echo ATT-QMIX; fi
}
gap33_base_mem_gb() { if [ "$1" = QMIX ]; then echo 4; else echo 8; fi; }   # measured peaks: 2.0 GB and 4.2 GB
gap33_expand() {  # "1-3" or "7,19" or "14" -> the task ids, one per line
  local part
  for part in ${1//,/ }; do
    if [[ "$part" == *-* ]]; then seq "${part%-*}" "${part#*-}"; else echo "$part"; fi
  done
}
