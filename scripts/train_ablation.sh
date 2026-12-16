#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
out="${RUNS:-runs/train}"
mkdir -p "$out"
IFS=, read -ra names <<< "${VARIANTS:-$variants}"
for v in "${names[@]}"; do
  [[ ",$variants," == *",$v,"* && ! -e "$out/$v.pt" ]] || { echo "Invalid variant or existing checkpoint: $v"; exit 1; }
  python -u -m sg_vem_jepa.train_pomdp --variants "$v" --suites libero_10 --data-root "$DATA_DIR" \
    --steps 2500 --batch-size 128 --train-demos 40 --val-demos 5 --num-prefix 8 --window-frames 6 \
    --projector-norm layer --no-actor-belief --no-abs-time --mem-drop 0.20 --gate-warmup-steps 800 \
    --seed 3072 --out-dir "$out"
done
