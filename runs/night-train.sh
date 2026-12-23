#!/bin/bash
# Gentle long training run on a big prepared corpus.
#  - 12 threads = one per physical core (only ~5% slower than 24, much less
#    heat and power; the desktop stays usable), lowest CPU priority
#  - resumes from the last checkpoint, stops cleanly after MAX_HOURS
#  - logs CPU temperature, frequency and memory every 30 s, fsync'ed so the
#    log survives a hard freeze (look at the last lines after a crash)
#
# usage: ./night-train.sh [-p preset] [-s steps] [-o out.ckpt] [-d datadir]
#                         [-t threads] [-H max_hours]
#   -p  model preset: tiny | small | base            (default small)
#   -s  total training steps                          (default 25000)
#   -o  checkpoint; resumed if it exists              (default <datadir>-<preset>.ckpt)
#   -d  prepared data directory                       (default data)
#   -t  threads                                       (default 12)
#   -H  stop cleanly (and save) after this many hours (default 8)
#   -g  train on the GPU (needs a binary built with "make cuda")
#   -l  peak learning rate                            (default 1e-3)
#   -b  batch size (sequences)                        (default 32)
#   -P  prompt for the periodic samples               (default "Policie oznámila, že")
# Training output goes to train-<checkpoint name>.log.
#
# examples:
#   ./night-train.sh -p base -s 40000          # 12.3M model, ~10 h total
#   ./night-train.sh -p base -s 40000 -H 6     # same, in 6-hour slices
#   ./night-train.sh -p base -s 40000 -g       # on the GPU: ~20 minutes
set -u
cd "$(dirname "$0")"
PRESET=small STEPS=25000 OUT="" DATA=data THREADS=12 MAX_HOURS=8 GPU=()
LR=1e-3 BATCH=32 PROMPT="Policie oznámila, že"
while getopts "p:s:o:d:t:H:gl:b:P:h" opt; do
  case $opt in
    p) PRESET=$OPTARG ;;
    s) STEPS=$OPTARG ;;
    o) OUT=$OPTARG ;;
    d) DATA=$OPTARG ;;
    t) THREADS=$OPTARG ;;
    H) MAX_HOURS=$OPTARG ;;
    g) GPU=(-gpu) ;;
    l) LR=$OPTARG ;;
    b) BATCH=$OPTARG ;;
    P) PROMPT=$OPTARG ;;
    *) sed -n '2,/^set -u/p' "$0" | sed '$d'; exit 2 ;;
  esac
done
OUT=${OUT:-$DATA-$PRESET.ckpt}
LOG=train-${OUT%.ckpt}.log
STAMP=$(date +%Y%m%d-%H%M)
HEALTH=health-$STAMP.log

(
  while true; do
    {
      printf '%s ' "$(date +%T)"
      sensors 2>/dev/null | awk '/Tctl|Tccd1|Tccd2/ {printf "%s%s ", $1, $2}'
      awk '{printf "load=%s ", $1}' /proc/loadavg
      awk '/MemAvailable/ {printf "memavail=%dMB ", $2/1024}' /proc/meminfo
      awk -F: '/MHz/ {s+=$2; n++} END {printf "avgMHz=%d", s/n}' /proc/cpuinfo
      if [ ${#GPU[@]} -gt 0 ]; then
        nvidia-smi --query-gpu=temperature.gpu,power.draw,utilization.gpu,memory.used \
          --format=csv,noheader,nounits 2>/dev/null | awk -F', ' '{printf " gpu=%s°C %sW util=%s%% mem=%sMB", $1, $2, $3, $4}'
      fi
      echo
    } >> "$HEALTH"
    sync "$HEALTH"
    sleep 30
  done
) &
MON=$!
trap 'kill $MON 2>/dev/null' EXIT

echo "=== $(date): preset=$PRESET steps=$STEPS out=$OUT data=$DATA batch=$BATCH lr=$LR threads=$THREADS ${GPU[*]} max=${MAX_HOURS}h health=$HEALTH" >> "$LOG"
timeout -s INT "${MAX_HOURS}h" nice -n 19 ../tint train -data "$DATA" -o "$OUT" -preset "$PRESET" \
  -batch "$BATCH" -lr "$LR" -steps "$STEPS" -eval-every 1000 -sample-every 2500 -prompt "$PROMPT" \
  -threads "$THREADS" "${GPU[@]}" >> "$LOG" 2>&1
echo "finished with status $? at $(date)" >> "$LOG"
