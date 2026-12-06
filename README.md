# Do Time-Series Foundation Models Use Their Spatial Neighbors?
### An Oracle-Based Study with Beijing Air-Quality Data

Ying Chen and Yanhe Ren. Final project for STP 598 Spatiotemporal Analysis, Arizona State University, Fall 2026.

Time-series foundation models such as Chronos-2 can take nearby monitoring stations as extra context. This project
measures how much of the information in those neighbors the model actually uses. We simulate a wind-driven
pollution field with a linear Gaussian integro-difference model, for which the Kalman filter and the Durbin–Levinson
recursion give the exact best forecasts with and without neighbors. The share of the available spatial information
that Chronos-2 recovers in context is

```
G   = R_own - R_all             (what the neighbors can add at best, exact)
rho = (R_uni - R_grp) / G       (share that Chronos-2 recovers by grouping the stations)
```

We map this share across wind speeds and spatial ranges, test two hypotheses about when it drops, compare the
model's group attention with the optimal kriging weights, and check the results on hourly PM2.5 from 12 Beijing
sites (UCI Beijing Multi-Site Air Quality data).

**Main results**
- Chronos-2 recovers a median of 43% of the spatial information one hour ahead and about 47% six hours ahead,
  falling to 27% at twelve hours. A control with unrelated companion series shows that the apparent rise of a
  plain `rho` with the horizon comes from cross-learning, not from better use of the neighbors.
- The share drops when many unrelated series join the group, and at longer horizons when the travel time between
  stations exceeds the model's 16-hour patch. Shifting upwind series by the travel time helps at all lags.
- Learned group attention is much better than plain averaging. Single heads rank the neighbors much like the
  optimal predictor, but they put too little weight on upwind stations.
- On Beijing, a VAR and space-time kriging forecast better than Chronos-2 and TimesFM 2.5 beyond one hour. The
  measured share (0.29 and 0.36 at one and six hours) is below what Beijing-like simulations predict, but the
  bootstrap intervals overlap the prediction.

## Repository layout

```
stpsim/                      library
  simulator.py               IDE simulator: latent field on a grid, stations observe grid cells
  oracles.py                 exact oracles: Kalman filter (all stations), Durbin-Levinson (own past),
                             brute-force Gaussian conditioning for checks and optimal weights
  experiment.py              one simulation run: data, oracles, Chronos-2 forecasts, cross-learning controls
  chronos_runner.py          Chronos-2 in univariate and grouped (multivariate) mode
  attention.py               records or replaces Chronos-2 group attention (uniform pooling)
  h1.py                      elongated domain for the lag experiment
  beijing.py                 download and preprocessing of the Beijing data
  classical.py               harmonic deseasonalizing, Yule-Walker AR, VAR, space-time covariance fits
                             (separable, Gneiting), kriging, lead-lag analysis
  timesfm_runner.py          TimesFM 2.5 wrapper
  metrics.py                 MSE, CRPS, interval coverage
scripts/                     entry points (see below)
configs/                     sweep definitions (YAML)
slurm/                       environment and job scripts for the ASU Sol cluster
summaries/                   result summaries used in the report (one folder per experiment)
outputs/                     figures and LaTeX tables of the report, regenerated from summaries/
tests/make_fake_beijing.py   synthetic Beijing-format data for offline tests
```

## Setup

Python 3.11. Install the dependencies with

```bash
pip install -r requirements.txt
pip install timesfm==3.0.2        # only for scripts/timesfm_eval.py
```

The Chronos-2 weights (`amazon/chronos-2`, and `autogluon/chronos-2-synth` for the pretraining check) and the
TimesFM weights (`google/timesfm-2.5-200m-pytorch`) are downloaded from Hugging Face on first use. The Beijing
data are downloaded from the UCI repository by `scripts/beijing_run.py --download`.

On a SLURM cluster, `slurm/setup_env.sh` creates the environment and `slurm/env.sh` sets it up for each job.
`scripts/launch_local.sh` runs a sweep as several single-thread processes sharing one GPU, for example
`bash scripts/launch_local.sh configs/sweep_main.yaml 10 1 cuda`.

## Reproducing the results

| Experiment | How to run | Summary | In the report |
|---|---|---|---|
| Checks of simulator and oracles | `python scripts/check_oracles.py` | `summaries/checks/` | Appendix C |
| Regime map, noise, distractors (41 settings x 20 seeds) | `python scripts/run_sweep.py --config configs/sweep_main.yaml`, then `python scripts/aggregate.py results/main` | `summaries/main_sweep/` | Figs 2, 3a-b, Appendix D |
| Cross-learning control (26 settings x 20 seeds) | `python scripts/run_sweep.py --config configs/sweep_control.yaml`, then `python scripts/aggregate.py results/control` | `summaries/cross_learning_control/` | Table 3, Appendix D |
| Lag experiment (H1) | `python scripts/run_h1.py`, then `python scripts/run_h1.py --aggregate` | `summaries/lag_experiment/` | Fig 3c, Appendix D |
| Attention, regime map | `python scripts/q3_attention.py`, then `python scripts/q3_attention.py --aggregate` | `summaries/attention/` | Fig 4a |
| Attention, per head | `python scripts/q3_attention.py --per-head --seeds 0-5 --n-windows 100 --out results/q3_heads --only <settings>`, then `--aggregate-heads` | `summaries/attention_heads/` | Fig 4b-c, Appendix D |
| Beijing analysis | `python scripts/beijing_run.py --download` | `summaries/beijing/` | Table 4, Fig 5a, Fig 6 |
| Bootstrap of the Beijing share | `python scripts/beijing_bootstrap.py` | `summaries/beijing/bootstrap.json` | Fig 5b, Appendix D |
| Beijing-like worlds | `python scripts/run_sweep.py --config configs/sweep_beijing_twin.yaml`, then `aggregate.py` | `summaries/beijing_like_worlds/` | Fig 5b, Appendix D |
| TimesFM 2.5 | `python scripts/timesfm_eval.py` | `summaries/timesfm/` | Table 4 |
| Chronos-2 trained on synthetic data only | `python scripts/beijing_run.py --model autogluon/chronos-2-synth --out results/beijing_synth` | `summaries/chronos_synth/` | Appendix D |

The per-head runs used the six settings `v{0.05,0.1,0.2}_phi{0.1,0.3}_nsr0.1_k0`. Raw run files go to `results/`
(not tracked). Each sweep skips runs that are already finished, and a seed fixes both the station layout and the
simulated data, so reruns reproduce the same numbers.

All figures and tables of the report are made from `summaries/` without running any model:

```bash
python scripts/fig_section2.py      # Figure 1 (data)
python scripts/fig_section3.py      # Figure 2 (error ladder)
python scripts/fig_section4.py      # Figures 3-6 (results, appendix)
python scripts/tab_section4.py      # Tables 3-4 and appendix tables
python scripts/tab_section2.py > outputs/tables/beijing_sites.tex
```

## The simulator

```
X_t = M X_{t-1} + eta_t,   eta_t ~ N(0, Q),  Q = Matern(range phi, nu = 3/2)
Z_t = X_t[stations] + eps_t,  eps_t ~ N(0, sigma_eps^2 I)
M[a, b] = persistence * softmax_b(-|g_a - g_b - v|^2 / (2 ell^2))
```

The field lives on a 20 x 20 grid, finer than the distance the wind moves it in one hour, so a signal takes about
d / |v| hours to travel between two stations a distance d apart along the wind. Rows of M sum to `persistence`
(0.95), so the field is stationary with a memory of about 20 hours.

## Compute

All experiments ran on one node of ASU's Sol cluster (24 CPU cores, one NVIDIA L40S). The largest sweeps took
about 30 to 75 minutes each.

## Data

Song Chen, Beijing Multi-Site Air Quality, UCI Machine Learning Repository, 2019. https://doi.org/10.24432/C5RK5G
