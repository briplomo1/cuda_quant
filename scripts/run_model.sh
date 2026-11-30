#!/usr/bin/env bash
# Thresholds from P1 (and the one-thread checks) for every layer of one model, run on the GPU
# server from the project folder:
#   bash scripts/run_model.sh mobilenetv2        # INT8, Release build
#   bash scripts/run_model.sh resnet20 4         # INT4, build in cmake-build-int4 (-DCALIB_BITS=4)
# Needs the model's layers from "prepare.py [--model M]": data/ for resnet20, data/<model>/
# otherwise. Always calibrates on the first 512 images.
# Writes results/raw/<model>[_int4]_layers.txt; scripts/model_accuracy.py turns its "result:"
# lines into thresholds files and runs the accuracy comparison.
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=$1
BITS=${2:-8}
if [ "$BITS" = 8 ]; then B=cmake-build-release; TAG=$MODEL; else B=cmake-build-int$BITS; TAG=${MODEL}_int$BITS; fi
if [ "$MODEL" = resnet20 ]; then DIR=data; else DIR=data/$MODEL; fi
OUT=results/raw/${TAG}_layers.txt
mkdir -p results/raw
# layer 00's input is the image, so it isn't calibrated
for F in $(ls "$DIR"/layer*_act.bin | sort | tail -n +2); do
    L=$(basename "$F" | sed 's/layer\([0-9]*\)_act.bin/\1/')
    echo "== layer $L bits $BITS"
    $B/calib "$F" --images 512
done > "$OUT"
echo "done: $OUT ($(grep -c '^result:' "$OUT") layers)"
