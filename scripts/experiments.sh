#!/usr/bin/env bash
# All experiments reported in the paper, on a 4-core CPU (no GPU), as two lanes of 2 threads.
#
#   bash scripts/experiments.sh main         # proposed shadow and matte models, in parallel
#   bash scripts/experiments.sh baseline     # thesis pix2pix baseline (14,000 iterations)
#   bash scripts/experiments.sh abl <name>   # one ablation: full rgb no_modeB no_adv no_pretrained small no_attention
#   bash scripts/experiments.sh ablations    # all seven ablations, one after the other
#   bash scripts/experiments.sh eval         # every evaluation -> results/*.json
#   bash scripts/experiments.sh all          # everything, in two parallel lanes
#
# Training budget. Each proposed model was given about two hours of training on two threads:
# the shadow model stopped after 5,250 of the 6,500 iterations of its cosine schedule
# (117.5 min) and the matte model after 7,250 of 12,000 (119.0 min); --stop-at reproduces
# these runs. Wall-clock time does not transfer between machines (on the same cloud VM type it
# varied by a third between sessions), so the baseline gets an iteration budget instead: run
# side by side with 2 threads each, one pix2pix iteration (batch 1) took 2.6-2.7 times less
# time than one iteration of the proposed model (batch 8), so 117.5 min of the proposed model
# correspond to 5,250 x 2.66 = about 14,000 pix2pix iterations.
#
# Every training command resumes from <out>/ckpt.pt and is skipped once <out>/final.pt exists.
# BASELINE_PAUSE=7000 stops the baseline after 7,000 iterations; running "baseline" again
# (without it) completes the run.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}

train() {  # train <out> <args...>
  local out=$1; shift
  if [[ -f "$out/final.pt" ]]; then echo "skip $out (done)"; return; fi
  mkdir -p "$out"
  $PY scripts/train.py --out "$out" "$@" >> "$out.stdout" 2>&1
}

SHADOW_MAIN="--task shadow --model lite --size large --iters 6500 --stop-at 5250 --snapshot-every 1000 --threads 2"
MATTE_MAIN="--task matte --model lite --size large --iters 12000 --stop-at 7250 --threads 2"
# thesis baseline (pix2pix, Keras-faithful: batch 1, Adam 1e-4, lambda 98); snapshots give its convergence
BASELINE="--task shadow --model pix2pix --iters 14000 --snapshot-every 2000 --threads 2"
# ablations: every variant with the same short schedule
ABL="--task shadow --model lite --iters 2000 --threads 2"

abl() {  # abl <name>
  case "$1" in
    full)          train runs/abl_full $ABL ;;
    rgb)           train runs/abl_rgb $ABL --output rgb ;;
    no_modeB)      train runs/abl_no_modeB $ABL --modeB-prob 0 ;;
    no_adv)        train runs/abl_no_adv $ABL --no-adv ;;
    no_pretrained) train runs/abl_no_pretrained $ABL --no-pretrained ;;
    small)         train runs/abl_small $ABL --size small ;;
    no_attention)  train runs/abl_no_attention $ABL --no-attention ;;
    *) echo "unknown ablation: $1"; exit 1 ;;
  esac
}

case "${1:-}" in
  main)
    train runs/shadow_lite_L $SHADOW_MAIN &
    train runs/matte_lite_L $MATTE_MAIN &
    wait
    ;;
  baseline)
    train runs/shadow_pix2pix $BASELINE ${BASELINE_PAUSE:+--pause-at $BASELINE_PAUSE}
    ;;
  abl)
    abl "${2:-}"
    ;;
  ablations)
    for a in full rgb no_modeB no_adv no_pretrained small no_attention; do abl "$a"; done
    ;;
  all)
    ( train runs/shadow_lite_L $SHADOW_MAIN; train runs/shadow_pix2pix $BASELINE
      for a in no_pretrained small no_attention; do abl "$a"; done ) &
    ( train runs/matte_lite_L $MATTE_MAIN
      for a in full rgb no_modeB no_adv; do abl "$a"; done ) &
    wait
    ;;
  eval)
    mkdir -p results
    T=${THREADS:-4}
    $PY scripts/evaluate.py --task shadow --identity --modes protocol,decoupled --out results/shadow_identity.json --threads "$T"
    $PY scripts/evaluate.py --task shadow --ckpt runs/shadow_lite_L/final.pt --out results/shadow_lite_L.json \
        --save-dir results/samples/shadow_lite_L --save-n 540 --threads "$T"
    $PY scripts/evaluate.py --task shadow --ckpt runs/shadow_pix2pix/final.pt --out results/shadow_pix2pix.json \
        --modes protocol,bicubic --save-dir results/samples/shadow_pix2pix --save-n 540 --threads "$T"
    $PY scripts/paired_test.py --a runs/shadow_pix2pix/final.pt --b runs/shadow_lite_L/final.pt \
        --out results/paired_shadow.json --threads "$T"  # image-by-image Wilcoxon test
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
    echo "usage: $0 main|baseline|abl <name>|ablations|all|eval"; exit 1 ;;
esac
