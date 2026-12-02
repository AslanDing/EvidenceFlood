# [Interpretable Compound Flood Forecasting with Evidence-Graded Explanations](https://arxiv.org/pdf/2611.35471)

Code for the Preprint paper of the same title. Four scenario forecasters predict water levels from
explicit future drivers (rain, ocean boundary, gate and pump operations). Every forecast peak is explained by driver
attribution (Q1), scenario changes (Q2) and the minimum crossing rainfall (Q3), and each kind of explanation is graded
with model checks, an observational check and paired simulator runs, with untrained model copies as controls.

![System overview](assets/overview.png)

*System overview. (a) Drivers of high water. (b) A forecaster maps the history and a scenario q = (R, S, T, W) of rain,
storm surge, tide and gate and pump operations to water levels and the peak margin, which three queries read: Q1
driver attribution, Q2 scenario change and Q3 minimum crossing rainfall. (c) Evidence grading gives each kind of
explanation an evidence class.*

This repository holds the method and the two study systems it is run on in the paper's main pipeline: Miami-Dade
(SF²Bench split S_6, part 1) and the simulated coastal drainage network *beta* (pystorms, SWMM), plus the interactive
assistant page built on the Miami-Dade forecasters.

## Interactive assistant page

![Interactive assistant page](assets/assistant_page.png)

*Miami-Dade, 2 September 2019 18:00, canal station BBCW10, Hybrid forecaster (seed 42): the map of the model's graph,
the forecast card, the linked nodes, the minimum crossing rainfall and the chat panel.*

The page replays the 2019 test year of the Miami-Dade case from saved data for the four models (seed 42), without live
data. The map draws the model's graph, with the canal stations colored by the margin of their forecast peak, and the
forecast card draws the measured stage of the past 72 h, the 48-h forecast under the issue-time scenario and the
high-water threshold. Below it the page lists the nodes linked to the selected station and gives the minimum crossing
rainfall with its evidence classes. Two tabs beside the chat show the Shapley values of the margin and the forecast
under added rain, a raised sea or a changed gate or pump setting. In the chat panel an open-weight LLM (gemma 4, about
26B parameters, run locally through ollama) answers questions about the forecast by calling the scenario forecaster as
a tool. Code checks every number of an answer against the tool outputs and replaces a failing answer by a template
written from those outputs, and every answer lists the evidence classes of the explanations it uses. Answers about a
changed scenario are simulated outcomes of the model, shown as information and never as instructions. The page was not
used in a study with people and is not deployed.

```bash
bash assistant/serve_llm.sh                       # ollama on 127.0.0.1:11535 (OLLAMA_BIN, OLLAMA_MODELS; or ASSISTANT_LLM_URL)
python -B assistant/web/server.py --port 8810     # then open http://localhost:8810 (English: /en)
```

The page reads the scenario-input runs `runs/miami/<model>_s42/` and the issue-time rain forecast of the Miami-Dade
pipeline (`ASSISTANT_RUNS`, `ASSISTANT_RAIN_FORECAST` to point elsewhere) and runs every query on the CPU.

## Layout

| Folder | Contents |
|---|---|
| `floodxai/` | The library: data and flux graph, the four forecasters, driver scenarios, training, metrics, the observational check and its verdict rules. |
| `miami/` | Miami-Dade pipeline: issue-time rain forecast, training, scenario evaluation, Q1 attribution, Q2/Q3 scenario grid, gradient XAI baselines, observational check and verdicts. `miami/data/` holds the rain unit factors and the station groups fixed on the 2018 validation year (the surge group was chosen by hand from the 2018 correlations; see `miami/station_groups.py`). |
| `simulator/` | The simulated network: storm generation and simulation, training on the storms, scenario evaluation with altered-input variants, paired simulator runs (true responses), the models' answers to the same changes, and the report that scores them. `simulator/inp/beta_stock_copy.inp` is a byte copy of the pystorms 1.0.0 network file. |
| `assistant/` | The interactive assistant page: query engine on one Miami-Dade forecaster (`engine.py`), the agent's tools with their evidence labels (`tools.py`, `labels.json`), the LLM agent loop and its guards (`agent.py`, `chat.py`, `prompts/`), the answer checks (`check.py`, with `briefcheck.py` and `m6_detectors.py`), background facts (`kb.py`, `kb.json`), the LLM client (`llm.py`, `serve_llm.sh`), and the web server and page (`web/`). |
| `assets/` | Figures used in this README. |

## The four forecasters

![Computational graphs of the four models](assets/models.png)

*Computational graphs of the four models as implemented (structure, not learned values). Badges give the Miami-Dade
parameter counts, the lock marks heads frozen at h(t0), and ±30 is the rate bound (cm/h).*

| `--model` | Paper name | Class in `floodxai/models.py` |
|---|---|---|
| `scenario_gnn` | Scenario GNN | `GraphConvNet`: every series is a node, 3 message-passing layers, one-shot head |
| `hybrid` | Hybrid forecaster | `WM3`: transformer + message-passing encoder plus an open-loop physical flux model |
| `physics_residual` | Physics + state residual | `WM2` with a bounded residual that sees only the stage history |
| `physics_only` | Physics-only | `WM2`: hour-by-hour water balance on the flux graph |

Every model is trained twice per seed: with the realized future drivers as inputs (`--info scenario`, the scenario
forecaster that the queries read) and without them (`--info reference`, the issue-time reference: no future rain, gate
and pump commands and surge held at their last value). The issue-time scenario q0 holds gate and pump commands and
surge at their last value and uses a statistical rain forecast fitted on the training years (`miami/make_rain_forecast.py`).

## Environment

* Models: Python 3.12.9, PyTorch 2.6.0 (CUDA 12.4), NumPy 1.26.4, pandas 2.2.3, SciPy 1.15.2, pyproj, shapely; run on
  NVIDIA A100 GPUs.
* Simulator: SWMM 5.2.4 through pyswmm 2.1.0 and swmm-toolkit 0.17.0, with the network files of pystorms 1.0.0, on CPUs.
* Assistant page: aiohttp and the openai client, with an open-weight LLM served by ollama (`assistant/serve_llm.sh`).

`requirements.txt` lists the packages. The simulator steps that run SWMM (`gen_storms.py`, `cf_truth.py`) need only
NumPy, pyswmm and pystorms, so they can use a separate environment (`SWMM_PY` in `simulator/run_pipeline.sh`).

## Data

* **SF²Bench** processed hourly files, <https://doi.org/10.7910/DVN/TU5UXE> (folders `Processed` and
  `Processed_tide` under `SFBench/dataset`).
* **AHED canal layer**: the public canal and stream layer of the Arc Hydro Enhanced Database (AHED) as a GeoJSON file;
  the flux graph is built from it.
* **Simulated network**: the stock pystorms network (`pip install pystorms==1.0.0`; a byte copy is in `simulator/inp/`).

Paths are set with environment variables (`floodxai/config.py`):

```bash
export FLOOD_BASE=/path/to/folder/with/SFBench          # holds SFBench/dataset
export FLOOD_AHED=/path/to/AHED_Canals_and_Streams.geojson
export FLOOD_RUNS=runs                                  # outputs (default <repo>/runs)
export FLOOD_CACHE=cache                                # data and graph cache (default <repo>/cache)
```

![Study domains and network structure](assets/study_systems.png)

*Study domains and network structure. (a) Miami-Dade stations over the AHED canal layer, (b) the flux graph read by
every model, (c) the simulated drainage network (schematic coordinates, no geographic scale). One key serves all
panels.*

## Running

Each pipeline is one script that runs every step in order (`SMOKE=1` runs a shortened version: few windows and epochs
for Miami-Dade, 12 storms and 2 paired-run issue times for the simulator):

```bash
bash miami/run_pipeline.sh                                   # DEVICE=cuda:0 SEEDS="42 43 44"
PY=python SWMM_PY=python bash simulator/run_pipeline.sh      # BETA_WORK=runs/simulator
```

The Miami-Dade steps, for one model and seed:

```bash
R=runs/miami; RF=$R/rain_forecast_S_6_p1_h48.npz
python miami/make_rain_forecast.py --horizon 48 --out $RF                       # issue-time rain (ridge, 2015-2017)
python miami/train.py --model hybrid --info scenario --seed 42 --out-dir $R/hybrid_s42
python miami/train.py --model hybrid --info reference --seed 42 --out-dir $R/hybrid_ref_s42
python miami/eval_scenario.py --run-dir $R/hybrid_s42 --rain-forecast $RF        # q0 and the substitution scenarios
python miami/eval_scenario.py --run-dir $R/hybrid_s42 --rain-forecast $RF --untrained --seed 0   # untrained copy
python miami/attribution.py --run-dir $R/hybrid_s42 --period test --rain-forecast $RF            # Q1
python miami/scenario_grid.py --run-dir $R/hybrid_s42 --period test --rain-forecast $RF          # Q2, Q3
python miami/xai_baselines.py --run-dir $R/hybrid_s42 --period test --stations miami/data/groups_S6p1_val_surge015.json
python miami/obs_check.py --run $R/hybrid_s42 --period test --stations miami/data/groups_S6p1_val_rain.json --group rain [--fe]
python miami/obs_judge.py --rule pooled --period test       # after all models, seeds and the untrained copies
python miami/obs_judge.py --rule strict --period test
```

The simulator steps:

```bash
python simulator/gen_storms.py run --n 900 --workers 8 && python simulator/gen_storms.py collect --split 600,150,150
python simulator/obs_check_beta.py groups --exclude J56,J57
python simulator/train_beta.py --model hybrid --seed 42 --out-dir runs/simulator/models/hybrid_s42
python simulator/eval_beta.py --run-dir runs/simulator/models/hybrid_s42 [--variant half|reversed] [--untrained]
python simulator/cf_truth.py plan --n 150 && python simulator/cf_truth.py run --n 150 --workers 8 && python simulator/cf_truth.py collect
python simulator/cf_model.py
python simulator/obs_check_beta.py run --period test --variants none,half,reversed [--fe]
python simulator/obs_check_beta.py judge --period test --rule pooled|strict [--variant half]
python simulator/cf_report.py > runs/simulator/cf/report.md
```

## What each step produces

| Step | Output (in the run folder) | Role in the paper |
|---|---|---|
| `train.py`, `train_beta.py` | `model.pt`, `graph.json`, `run_summary.json` (per-epoch history, val/test metrics with persistence and climatology) | forecasters |
| `eval_scenario.py`, `eval_beta.py` | `scenario_eval*/summary.json`, `peaks_<period>.npz` (forecast peak per window and station under every scenario) | forecast skill under q0; input of the observational check |
| `attribution.py` | `attribution/attrib_<period>.npz`: exact Shapley values of rain, surge and tide for each peak, their interaction, the margin | Q1; efficiency (sum = peak) is a model check |
| `scenario_grid.py` | `scenario_grid/cf_<period>.npz`: margins on an added-rain x raised-surge grid, minimum crossing rain A*, surge s*, statuses | Q2, Q3 |
| `xai_baselines.py` | `xai_baselines/<period>_<group>.json`: integrated gradients and an unconstrained counterfactual | comparison with standard XAI |
| `obs_check.py`, `obs_check_beta.py` | `obs_check_<period>_<group>[_fe].json`: substitution slope, sign agreement, shuffled-driver and untrained controls | observational evidence |
| `obs_judge.py` | `obs_judge_<rule>_<period>.json`: verdicts of the pooled and strict rules over three seeds | observational evidence |
| `cf_truth.py`, `cf_model.py`, `cf_report.py` | `cf/truth.npz`, `cf/model/*.npz`, `cf/report.json`: response ratio k, sign agreement, Shapley and interaction recovery, threshold decisions, against the numerical noise floor | paired simulator evidence |

Evidence classes (supported, supported in part, shown wrong, not checkable, not tested) are assigned from these
outputs as described in the paper; for the observational check the verdict rules are coded in `floodxai/evidence.py`
and `miami/obs_judge.py`.

## Not included

Trained checkpoints, run outputs, simulated storm sets and paired-run archives, and the datasets are not part of this
repository.
