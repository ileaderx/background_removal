#!/usr/bin/env bash
# All experiments reported in the paper, on a 4-core CPU (no GPU).
#
#   bash scripts/experiments.sh main        # proposed models          (2 x 2 threads, ~3 h)
#   bash scripts/experiments.sh lane1       # thesis pix2pix baseline, then 2 ablations (2 threads)
#   bash scripts/experiments.sh lane2       # remaining shadow ablations              (2 threads)
#   bash scripts/experiments.sh eval        # every evaluation -> results/*.json
#   bash scripts/experiments.sh all         # main, then lane1 and lane2 in two parallel lanes
#
# Every training command resumes from <out>/ckpt.pt and is skipped once
# <out>/final.pt exists, so a lane can simply be started again after an
# interruption.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}

train() {  # train <out> <args...>
  local out=$1; shift
  if [[ -f "$out/final.pt" ]]; then echo "skip $out (done)"; return; fi
  mkdir -p "$out"
  $PY scripts/train.py --out "$out" "$@" >> "$out.stdout" 2>&1
}

ABL="--task shadow --model lite --iters 2000 --threads 2"
SHADOW_MAIN="--task shadow --model lite --size large --iters 6500 --snapshot-every 1000 --threads 2"
MATTE_MAIN="--task matte --model lite --size large --iters 12000 --threads 2"

case "${1:-}" in
  main)
    train runs/shadow_lite_L $SHADOW_MAIN &
    train runs/matte_lite_L $MATTE_MAIN &
    wait
    ;;
  all)
    # two lanes of 2 threads each on a 4-core CPU; safe to restart at any time
    ( train runs/shadow_lite_L $SHADOW_MAIN; bash "$0" lane1 ) &
    ( train runs/matte_lite_L $MATTE_MAIN; bash "$0" lane2 ) &
    wait
    ;;
  lane1)
    # thesis baseline (pix2pix, Keras-faithful: bs 1, Adam 1e-4, lambda 98); snapshots give the
    # accuracy at equal training time with the proposed model
    train runs/shadow_pix2pix --task shadow --model pix2pix --iters 24000 --snapshot-every 3000 --threads 2
    train runs/abl_no_pretrained $ABL --no-pretrained
    train runs/abl_small $ABL --size small
    ;;
  lane2)
    train runs/abl_full $ABL
    train runs/abl_rgb $ABL --output rgb
    train runs/abl_no_adv $ABL --no-adv
    train runs/abl_no_modeB $ABL --modeB-prob 0
    train runs/abl_no_attention $ABL --no-attention
    ;;
  eval)
    mkdir -p results
    T=${THREADS:-4}
    $PY scripts/evaluate.py --task shadow --identity --modes protocol,decoupled --out results/shadow_identity.json --threads "$T"
    $PY scripts/evaluate.py --task shadow --ckpt runs/shadow_lite_L/final.pt --out results/shadow_lite_L.json \
        --save-dir results/samples/shadow_lite_L --save-n 540 --threads "$T"
    $PY scripts/evaluate.py --task shadow --ckpt runs/shadow_pix2pix/final.pt --out results/shadow_pix2pix.json \
        --modes protocol,bicubic --save-dir results/samples/shadow_pix2pix --save-n 540 --threads "$T"
    for run in shadow_pix2pix shadow_lite_L; do  # convergence curves
      for s in runs/$run/snapshot_*.pt; do
        [[ -f "$s" ]] || continue
        $PY scripts/evaluate.py --task shadow --ckpt "$s" --modes protocol \
            --out "results/curve_${run}_$(basename "$s" .pt).json" --threads "$T"
      done
    done
    for r in runs/abl_*; do
      [[ -f "$r/final.pt" ]] || continue
      $PY scripts/evaluate.py --task shadow --ckpt "$r/final.pt" --modes protocol,decoupled \
          --out "results/$(basename "$r").json" --threads "$T"
    done
    $PY scripts/evaluate.py --task matte --ckpt runs/matte_lite_L/final.pt --out results/matte_lite_L.json \
        --upsample guided,bilinear --threads "$T"
    ;;
  *)
    echo "usage: $0 main|lane1|lane2|all|eval"; exit 1 ;;
esac
