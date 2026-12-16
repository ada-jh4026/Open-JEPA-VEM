#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
out="${OUT:-runs/eval-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$(dirname "$out")"
mkdir "$out"
for v in ${variants//,/ }; do cp "${WEIGHTS:-checkpoints}/$v.pt" "$out/"; done
demo_start="${DEMO_START:-40}"
episodes="${EPISODES:-5}"
common=(--runs-dir "$out" --data-root "$DATA_DIR" --suites libero_10 --episodes-per-task "$episodes" --eval-demo-start "$demo_start" --num-eval-workers "${WORKERS:-1}")
python -u -m sg_vem_jepa.eval_pomdp "${common[@]}" --variants "$variants"
python -u -m sg_vem_jepa.eval_pomdp "${common[@]}" --variants sg_vem_hybrid --surprise-filter --out-suffix _surp_filter --skip-offline
python -u -m sg_vem_jepa.eval_dynamic_pomdp --runs-dir "$out" --data-root "$DATA_DIR" --out-dir "$out/dynamic_pomdp" --demo-start "$demo_start" --episodes-per-task "$episodes" --num-workers "${WORKERS:-1}" --scenarios occlusion_blackout,object_slip_reset
python scripts/latency.py "$out"
echo "$out"
