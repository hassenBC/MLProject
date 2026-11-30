#!/usr/bin/env bash
# Heartbeat for long runs: every INTERVAL seconds, one block with
#   - Izar SLURM jobs (state, elapsed, node), the last progress line of each job log,
#     and GPU use of each running job
#   - local Python runs of this project (pid, elapsed, CPU, memory) and free memory
# Stops by itself once no SLURM job matching JOBS is left and no local run is alive.
#
# Usage: REMOTE=user@cluster RDIR=/path/to/project/on/cluster scripts/heartbeat.sh [interval_s=120] [log=outputs/heartbeat.log]
#   env: REMOTE (ssh target), RDIR (project dir on the cluster), JOBS (job-name prefix, default cl_)

INTERVAL=${1:-120}
LOG=${2:-outputs/heartbeat.log}
REMOTE=${REMOTE:?set REMOTE=user@cluster}
RDIR=${RDIR:?set RDIR to the project directory on the cluster}
JOBS=${JOBS:-cl_}
PATTERN='scripts/(run_clustering|cluster_[a-z_]+|run_cv)\.py'

ssh_q() { timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=15 "$REMOTE" "$1" 2>/dev/null \
  | grep -v -i -E 'quantum|store now|upgraded|SCITAS|Authorized|scitas-doc'; }

beat() {
  echo "=== $(date '+%F %T')"
  remote=$(ssh_q "
    squeue -u \$USER -h -o '%i|%j|%T|%M|%R' | grep '|$JOBS' | while IFS='|' read id name st el node; do
      echo \"job \$id \$name \$st elapsed \$el \$node\"
      log=\$(ls $RDIR/slurm/\${name}_\${id}.log 2>/dev/null)
      [ -n \"\$log\" ] && echo \"   last: \$(grep -E 'fold|saved|date acc|passed|failed|Error|Traceback|^cluster_' \$log | tail -1)\"
      [ \"\$st\" = RUNNING ] && echo \"   gpu:  \$(srun --jobid=\$id --overlap nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader </dev/null 2>/dev/null)\"
    done; echo __end__")
  if [ -z "$remote" ]; then echo "cluster: unreachable"; RJOBS=-1
  else
    echo "$remote" | grep -v __end__
    RJOBS=$(echo "$remote" | grep -c '^job ')
    [ "$RJOBS" = 0 ] && echo "cluster: no $JOBS* jobs in the queue"
  fi
  LJOBS=$(pgrep -f -c "$PATTERN" || true)
  if [ "$LJOBS" -gt 0 ]; then
    ps -o pid=,etime=,pcpu=,rss=,args= -p "$(pgrep -f -d, "$PATTERN")" \
      | awk '{printf "local pid %s elapsed %s cpu %s%% mem %.1f GB  %s %s\n", $1, $2, $3, $4/1048576, $6, $7}'
  else echo "local: no runs"; fi
  free -m | awk '/Mem:/ {printf "local memory: %.1f of %.1f GB available\n", $7/1024, $2/1024}'
}

while true; do
  beat > >(tee -a "$LOG")  # not a pipe: beat must run in this shell to set RJOBS / LJOBS
  sleep 1
  if [ "$RJOBS" = 0 ] && [ "$LJOBS" = 0 ]; then echo "nothing left to watch" | tee -a "$LOG"; exit 0; fi
  sleep "$INTERVAL"
done
