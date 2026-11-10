#!/bin/bash
# The simulated coastal network (pystorms beta, SWMM 5.2.4): storms, forecasters, paired runs, evidence.
#   PY=<python with torch>  SWMM_PY=<python with pyswmm + pystorms>  bash simulator/run_pipeline.sh
#   DEVICE=cuda:0 SEEDS="42 43 44" BETA_WORK=runs/simulator                    (defaults)
#   SMOKE=1 bash simulator/run_pipeline.sh     (12 storms, 2 epochs, 2 paired-run issue times, seeds 42-44)
# One SWMM run per process, at most 8 in parallel (--workers).  Outputs: $BETA_WORK (see simulator/sim_paths.py).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
SWMM_PY=${SWMM_PY:-$PY}
DEV=${DEVICE:-cuda:0}
SEEDS=${SEEDS:-"42 43 44"}
MODELS="scenario_gnn hybrid physics_residual physics_only"
N=900; SPLIT=600,150,150; N_CF=150; TRAIN_X=""
if [ "${SMOKE:-0}" = "1" ]; then
  N=12; SPLIT=6,3,3; N_CF=2; TRAIN_X="--epochs 2"
  BETA_WORK=${BETA_WORK:-runs/simulator_smoke}
  export BETA_STORMS_TAG=s12
fi
export BETA_WORK=${BETA_WORK:-runs/simulator}
M=$BETA_WORK/models

# 1. seeded storms on the adopted simulator settings, split by storm (paper: 900 = 600 / 150 / 150)
$SWMM_PY simulator/gen_storms.py run --n $N --workers 8
$SWMM_PY simulator/gen_storms.py collect --split $SPLIT
# 2. node groups of the checks (from the graph) and the per-node p95 thresholds
$PY simulator/obs_check_beta.py groups --exclude J56,J57

# 3. the four forecasters (realized future rain and surge, gate / weir / pump settings held)
for s in $SEEDS; do for m in $MODELS; do
  [ -f "$M/${m}_s$s/run_summary.json" ] || $PY simulator/train_beta.py --model $m --seed $s --device $DEV \
      --out-dir "$M/${m}_s$s" $TRAIN_X
done; done

# 4. scenario evaluation: trained runs, altered-input variants, untrained copies (init seed 0)
for m in $MODELS; do
  for s in $SEEDS; do for v in none half reversed; do
    $PY simulator/eval_beta.py --run-dir "$M/${m}_s$s" --variant $v --device $DEV
  done; done
  $PY simulator/eval_beta.py --run-dir "$M/${m}_s42" --untrained --init-seed 0 --device $DEV
done

# 5. paired runs on the simulator: one issue time per test storm x 51 runs (realized, +rain, +outlet stage, both,
#    Shapley coalitions, two noise-floor runs)
$SWMM_PY simulator/cf_truth.py plan --n $N_CF
$SWMM_PY simulator/cf_truth.py run --n $N_CF --workers 8
$SWMM_PY simulator/cf_truth.py collect
# 6. the same driver changes fed to every model
$PY simulator/cf_model.py --device $DEV

# 7. observational-check rules on the simulator (do they reject the altered-input variants?)
$PY simulator/obs_check_beta.py run --period test --variants none,half,reversed
$PY simulator/obs_check_beta.py run --period test --variants none,half,reversed --fe
for v in none half reversed; do
  $PY simulator/obs_check_beta.py judge --period test --rule pooled --variant $v
  $PY simulator/obs_check_beta.py judge --period test --rule pooled --variant $v --fe
  $PY simulator/obs_check_beta.py judge --period test --rule strict --variant $v
done

# 8. paired-run evidence: response ratio k, sign agreement, Shapley, interaction, threshold decisions
$PY simulator/cf_report.py > "$BETA_WORK/cf/report.md"
echo "simulator pipeline done: $BETA_WORK"
