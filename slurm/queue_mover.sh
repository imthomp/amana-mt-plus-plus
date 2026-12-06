#!/bin/bash
#SBATCH --job-name=AM_queue_mover
#SBATCH --partition=m9
#SBATCH --qos=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=512M
#SBATCH --time=12:00:00
#SBATCH --output=results/logs/%x_%j.out
# Stage-2 scoring tasks wait on dw (qos matrix) while cs A100s (same A100-SXM4-80GB) free up one at a time.
# Every 2 min: if a non-drained cs node has a free A100, move ONE pending AM_score_stage2 task there with its
# TimeLimit in the same update (a Partition change otherwise resets it to the cs default of 24 h). If it is
# not running a minute later (e.g. not enough memory on that node), move it back to dw. Exits when no AM
# score task is pending. Order: longest metric first.
set -u
declare -A LIMIT=([xCOMET-XXL]=10:00:00 [CometKiwi-23-XXL]=06:00:00 [xCOMET-XL]=05:20:00 [xCOMET-XXL-QE]=03:20:00)
ORDER="xCOMET-XXL CometKiwi-23-XXL xCOMET-XL xCOMET-XXL-QE"
free_cs() {
  sinfo -h -p cs -N -O 'NodeList:10,StateCompact:8,Gres:14,GresUsed:30' | sort -u |
    awk '$2!~/drain|down/{split($3,a,":"); split($4,b,":"); sub(/\(.*/,"",b[3]); f+=a[3]-b[3]} END{print f+0}'
}
while true; do
  pending=$(squeue -u "$USER" -h -r -t PD -o '%i %j %P %r' | grep 'AM_score_stage2_' | grep -v Dependency)
  [ -z "$pending" ] && { echo "$(date +%F' '%T) nothing pending; exit"; exit 0; }
  if [ "$(free_cs)" -gt 0 ]; then
    for m in $ORDER; do
      t=$(echo "$pending" | awk -v n="AM_score_stage2_$m" '$2==n && $3!="cs"{print $1; exit}')
      [ -z "$t" ] && continue
      scontrol update JobId="$t" Partition=cs QOS=cs TimeLimit="${LIMIT[$m]}" && echo "$(date +%F' '%T) moved $t ($m) to cs"
      sleep 60
      if [ "$(squeue -h -j "$t" -o %T)" = PENDING ]; then
        scontrol update JobId="$t" Partition=dw,dwmatrix QOS=matrix TimeLimit="${LIMIT[$m]}" && echo "$(date +%F' '%T) $t did not start on cs; moved back"
      fi
      break
    done
  fi
  sleep 120
done
