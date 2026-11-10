#!/bin/bash
# Miami-Dade (SF2Bench split S_6, part 1): the whole pipeline of the paper, step by step, on one GPU.
#   FLOOD_BASE=<folder with SFBench/dataset> FLOOD_AHED=<AHED geojson> bash miami/run_pipeline.sh
#   DEVICE=cuda:0 SEEDS="42 43 44" bash miami/run_pipeline.sh      (defaults)
#   SMOKE=1 bash miami/run_pipeline.sh                              (2 epochs, few windows, seed 42)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
DEV=${DEVICE:-cuda:0}
SEEDS=${SEEDS:-"42 43 44"}
MODELS="scenario_gnn hybrid physics_residual physics_only"
R=${FLOOD_RUNS:-runs}/miami
RF=$R/rain_forecast_S_6_p1_h48.npz
D=miami/data
TRAIN_X=""; EVAL_X=""; GRID_X=""; OBS_X=""
XAI_S="--n-windows 240 --cf-steps 150"; XAI_R="--n-windows 120 --max-stations 10 --cf-steps 150"
if [ "${SMOKE:-0}" = "1" ]; then
  SEEDS=42; R=$R/smoke
  TRAIN_X="--epochs 2 --max-train-windows 600 --max-eval-windows 200"
  EVAL_X="--max-eval-windows 200"; GRID_X="--max-windows 32"; OBS_X="--n-boot 50"
  XAI_S="--n-windows 4 --cf-steps 10"; XAI_R="--n-windows 4 --max-stations 2 --cf-steps 10"
fi
mkdir -p "$R"
s0=$(echo $SEEDS | cut -d' ' -f1)          # the untrained copy uses the architecture of this seed's run

# 1. issue-time rain forecast (ridge, fit on 2015-2017)
[ -f "$RF" ] || $PY miami/make_rain_forecast.py --horizon 48 --out "$RF"

# 2. scenario forecasters (realized future drivers in training) and issue-time references
for s in $SEEDS; do for m in $MODELS; do
  [ -f "$R/${m}_s$s/run_summary.json" ] || $PY miami/train.py --model $m --info scenario --seed $s --device $DEV \
      --out-dir "$R/${m}_s$s" $TRAIN_X
  [ -f "$R/${m}_ref_s$s/run_summary.json" ] || $PY miami/train.py --model $m --info reference --seed $s --device $DEV \
      --out-dir "$R/${m}_ref_s$s" $TRAIN_X
done; done

# 3. scenario evaluation (q0 and the substitution scenarios), the untrained copies (init seed 0) and the references
for m in $MODELS; do
  for s in $SEEDS; do
    $PY miami/eval_scenario.py --run-dir "$R/${m}_s$s" --rain-forecast "$RF" --device $DEV $EVAL_X
    $PY miami/eval_scenario.py --run-dir "$R/${m}_ref_s$s" --rain-forecast "$RF" --scenarios q0 --device $DEV $EVAL_X
  done
  $PY miami/eval_scenario.py --run-dir "$R/${m}_s$s0" --rain-forecast "$RF" --untrained --seed 0 --device $DEV $EVAL_X
done

# 4. explanations: Q1 driver attribution, Q2/Q3 scenario grid (minimum crossing rainfall), the two XAI baselines
for m in $MODELS; do for s in $SEEDS; do for per in val test; do
  $PY miami/attribution.py --run-dir "$R/${m}_s$s" --period $per --rain-forecast "$RF" --device $DEV ${GRID_X}
  $PY miami/scenario_grid.py --run-dir "$R/${m}_s$s" --period $per --rain-forecast "$RF" --device $DEV ${GRID_X}
done
  $PY miami/xai_baselines.py --run-dir "$R/${m}_s$s" --period test --stations $D/groups_S6p1_val_surge015.json \
      --rain-forecast "$RF" $XAI_S --device $DEV
  $PY miami/xai_baselines.py --run-dir "$R/${m}_s$s" --period test --stations $D/groups_S6p1_val_rain.json \
      --rain-forecast "$RF" $XAI_R --device $DEV
done
  for per in val test; do      # attribution of the untrained copy (control for "the model learned this")
    $PY miami/attribution.py --run-dir "$R/${m}_s$s0" --period $per --rain-forecast "$RF" --untrained --device $DEV ${GRID_X}
  done
done

# 5. observational check: station groups fixed on 2018 (miami/data), pooled and within-station slopes, untrained copy
for m in $MODELS; do for per in val test; do for g in rain:groups_S6p1_val_rain surge:groups_S6p1_val_surge015; do
  for fe in "" "--fe"; do
    for s in $SEEDS; do
      $PY miami/obs_check.py --run "$R/${m}_s$s" --period $per --stations $D/${g#*:}.json --group ${g%%:*} $fe $OBS_X
    done
    $PY miami/obs_check.py --run "$R/${m}_s$s0" --period $per --stations $D/${g#*:}.json --group ${g%%:*} $fe --untrained $OBS_X
  done
done; done; done
for per in val test; do
  $PY miami/obs_judge.py --rule pooled --period $per --runs "$R"
  $PY miami/obs_judge.py --rule strict --period $per --runs "$R"
done
echo "miami pipeline done: $R"
