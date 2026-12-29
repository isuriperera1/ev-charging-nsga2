# EV charging capacity expansion under demand uncertainty (CM4607 Part A)

Censored-demand ML model (XGBoost AFT) + scenario generator + capacity-conserving simulator + NSGA-II, on the UrbanEV Shenzhen data
(275 zones, 181 days, 17,532 piles). Decision: where to add up to 10% more ports. An adaptive step (E10) refits on a new month and re-plans.

## Run it
```
pip install -r requirements.txt
git clone --depth 1 https://github.com/IntelligentSystemsLab/UrbanEV.git UrbanEV   # data (or set CW_DATA to the folder with occupancy.csv)
python run_all.py            # QUICK demo on CPU, about 2 minutes (106 s measured on Kaggle); writes results/run_all_quick/
python run_all.py --test     # run the 52 tests first, then the demo
python run_all.py --full --device cuda   # real settings, one seed, on a GPU (357 s on one T4, 19 Dec, adaptive step included)
python demo_trace.py         # one NSGA-II generation step by step (selection, crossover, mutation, decoder, survival), about 30 s on CPU
```
Data: UrbanEV, https://github.com/IntelligentSystemsLab/UrbanEV (cloned into this folder, or `CW_DATA`). Seed: 0 everywhere unless a script says otherwise.
Results were produced on a Kaggle notebook (Python 3.13.16, 2 x Tesla T4; versions in `requirements.txt`). On one T4 the real-settings run of the pipeline
(`--full --device cuda`, without the adaptive step) took 198 s and gave the chosen layout 737 ports in 34 zones, held-out unmet 50.0 against 221.6 with no new ports.
Everything is seeded; GPU sums can differ from CPU sums at about 1e-5. Quick-demo numbers use tiny settings and are not results.

## Modules and files
| File | Module |
|---|---|
| `src/data.py` | 1 Data: load, unit checks, stuck-reading cleaning, calendar, weather, zone features, splits |
| `src/ml.py` | 2 ML: XGBoost AFT censored-demand model, naive and seasonal baselines, synthetic-censoring test |
| `src/scenarios.py` | 3 Scenarios: conditions day x residual day x growth case; model-free scenarios (observed days x growth) |
| `src/simulator.py` | 4 Simulator: capacity-conserving spill-over (PyTorch, batched) |
| `src/decoder.py`, `src/optimise.py` | 5 NSGA-II and fitness: 277-gene chromosome and decoder, greedy path, baselines, hypervolume |
| `src/bound.py` | 6 Bound scorer: exact max-flow redistribution (optimistic bound, audit only) |
| `src/stats.py`, `e4_run.py`, `e4_analyse.py` | 7 Evaluation: 30-seed comparison, Mann-Whitney U, A12, Holm |
| `src/decision.py`, `final_run.py` | 8 Plan selection: compromise plan (closest to the ideal point after normalising each objective), spend levels, held-out scoring, plots |
| `src/world.py` | shared set-up: data -> demand model -> scenario factory |
| `config.py` | every setting in one place |
| `tests/` | 52 tests: simulator, decoder (including the worked example), optimiser, ML, scenarios, stats, bound, decision |

## Experiments (script, what it answers, measured run time)
| Script | Experiment | Time |
|---|---|---|
| `t0_run.py` | T0: no-expansion shortage by growth case and by which days supply the conditions | 5 s |
| `e2_run.py` | E2: synthetic censoring (5 cap levels, 5 seeds) and real held-out accuracy | 96 s |
| `e4_run.py`, `e4_analyse.py` | E4: seeded and unseeded NSGA-II, random search, baselines; 30 seeds; statistics | about 45 min on two T4 |
| `final_run.py` | E5 (greedy path vs front), E7 (held-out scoring), chosen layout, map | 6 to 8 min on a T4 |
| `bound_run.py` | audit of the simulator against the max-flow bound | 267 s (CPU) |
| `e10_run.py` | E10: December update, cold start, two plans scored on the same Jan-Feb cases | 152 s |
| `e9_run.py` | E9: AFT vs seasonal demand model, five matched seeds, scored on observed days x growth | 711 s |
| `e8_run.py` | E8: growth case, spill-over share, zone charge, layouts held fixed | 20 s |
| `e3_run.py` | E3: population size at equal evaluation budgets (limited comparison) | 515 s |
| `convergence_run.py` | convergence plot: hypervolume against evaluations, seeded vs unseeded NSGA-II, 5 seeds | about 10 min on a T4 |
| `demo_trace.py` | one NSGA-II generation traced step by step, for the demonstration | about 30 s on CPU |
| `pipeline.py`, `scen_run.py`, `ml_run.py`, `dev_run.py` | development scripts (earlier slices of the pipeline) | minutes |

Run the single-experiment scripts from this folder (`python e9_run.py`, etc.); each writes into `results/`.

## Report figures and visualisations
- `figures/report/`: Figures 1–3 of the report (system overview, modular architecture, chromosome decoding).
- `figures/`: Pareto front, map and convergence plot from the full run.
- `viz/`: the Kaggle cells that drew the simulator replays, NSGA-II evolution and dashboards used for Figures 4–8 (see `viz/README.md`).

## Headline result (full settings, seed 0)
Recommended plan: 737 new ports in 34 zones (cost 1,247 port-equivalents, 42% of the 1,753-port allowance).
On held-out January–February 2023 days scaled by growth, simulated mean shortage fell by 58.9% and worst-10%-day shortage (CVaR) by 62.2% against no expansion.
Seeded NSGA-II beat greedy, proportional, random and unseeded search on hypervolume over 30 seeds.

## Use of AI tools
Claude (Anthropic) and ChatGPT (OpenAI) were used during this coursework, as acknowledged in the report. Some commits were made through Claude Code and list Claude as a co-author.

