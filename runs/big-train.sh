#!/bin/bash
# From a vertical corpus to a trained bigger model on the GPU, in one command:
#
#   nohup ./big-train.sh NAME /path/corpus.vert[.gz] [more.vert ...] &
#
# 1. "tint prep" into runs/NAME/ (skipped if NAME/meta.json exists)
# 2. computes the number of steps for EPOCHS passes over the data
# 3. trains NAME-PRESET.ckpt with night-train.sh on the GPU (health log,
#    stops cleanly after HOURS; run the same command again to continue)
#
# Optional settings (environment variables), e.g.
#   PRESET=medium EPOCHS=2 nohup ./big-train.sh syn750 corpus.vert &
#
#   PRESET     model size: small|base|medium|large   (default large, ~52M params)
#   EPOCHS     passes over the training data, may be fractional (default 1)
#   VOCAB      BPE vocabulary size                     (default 8192)
#   LEMMA_COL  lemma column of the vertical            (default 2)    
#   DOC        document structure                      (default doc)
#   PAR        structures ending a line                (default p; poetry: l)
#   STANZA     structures ending with an empty line    (default none; poetry: lg)
#   LR         peak learning rate                      (default 6e-4)
#   BATCH      sequences per step                      (default 32)
#   HOURS      stop (and save) after this many hours   (default 12)
#   PROMPT     prompt for the periodic samples
#
# Measured on the RTX 5060 Ti (TF32, batch 32): medium 73k tokens/s, large 43k tokens/s.
set -euo pipefail
cd "$(dirname "$0")"
if [ $# -lt 2 ]; then
  sed -n '2,/^set -euo/p' "$0" | sed '$d'
  exit 2
fi
NAME=$1
shift
PRESET=${PRESET:-large} EPOCHS=${EPOCHS:-1} VOCAB=${VOCAB:-8192} LEMMA_COL=${LEMMA_COL:-2}
DOC=${DOC:-doc} PAR=${PAR:-p} STANZA=${STANZA:-} LR=${LR:-6e-4} BATCH=${BATCH:-32}
HOURS=${HOURS:-12} PROMPT=${PROMPT:-"Policie oznámila, že"}

if [ ! -f "$NAME/meta.json" ]; then
  echo "=== $(date): preparing $NAME from $*"
  nice -n 19 ../tint prep -o "$NAME" -vocab "$VOCAB" -lemma-col "$LEMMA_COL" -doc "$DOC" -par "$PAR" \
    ${STANZA:+-stanza "$STANZA"} "$@" 2>&1 | tee "prep-$NAME.log"
fi

case $PRESET in
  medium|large) CTX=256 ;;
  tiny) CTX=64 ;;
  *) CTX=128 ;;
esac
read -r TOKENS STEPS < <(python3 -c '
import json, sys
t = json.load(open(sys.argv[1]))["train_tokens"]
print(t, max(1, round(float(sys.argv[2]) * t / (int(sys.argv[3]) * int(sys.argv[4])))))
' "$NAME/meta.json" "$EPOCHS" "$BATCH" "$CTX")
echo "=== $(date): $TOKENS training tokens, $EPOCHS epoch(s) = $STEPS steps of $BATCH x $CTX; log: train-$NAME-$PRESET.log"
exec ./night-train.sh -g -p "$PRESET" -s "$STEPS" -d "$NAME" -o "$NAME-$PRESET.ckpt" \
  -l "$LR" -b "$BATCH" -H "$HOURS" -P "$PROMPT"
