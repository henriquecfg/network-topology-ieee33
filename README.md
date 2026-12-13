# Distribution topology identification under meter loss

Can a model identify the active radial feeder when a whole section loses telemetry? This experiment compares a supervised **adaptation of PI-GMAE**, **XGBoost with physical features** and a **minimum voltage mismatch rule** on six configurations of a modified IEEE 33-bus feeder. The common outcome is the fraction of observations assigned to the correct tree. The adapted neural model also estimates voltage magnitude and angle. Net injections are evaluated using the estimated phasors and selected tree.

[Research briefing](results/study/ieee33-topology.pdf) · [Full report](results/study/report.md) · [Paired estimates](results/study/metrics/paired.csv) · [Makefile](Makefile)

## Reproduce the study

Run these commands from the repository root on Linux or WSL. Install GNU Make 4.3 or newer, `flock` (util-linux) and `uv` first. The first setup needs access to package indexes or a populated uv cache. Make uses Python 3.12 from `.venv` without requiring shell activation. Direct dependencies are pinned in [requirements.txt](requirements.txt) and the [Makefile](Makefile).

### Choose one command for a fresh checkout

**GPU is preferred by default** (`DEVICE=auto`).

```sh
make all
```

Make uses `nvidia-smi` to choose the initial wheels. On a supported NVIDIA system, the default setup installs CUDA 13 builds of PyTorch, XGBoost and CuPy. It checks PyTorch with a matrix product and XGBoost with a small fit and prediction. When CUDA is unavailable, auto mode can run on CPU. Check the `PyTorch device` and `XGBoost device` line printed by `make setup`.

```sh
make all DEVICE=gpu    # Require CUDA for both models (alias: DEVICE=cuda)
make all DEVICE=cpu    # Use CPU even if CUDA is available
```

A CPU-only environment upgrades automatically when GPU support is requested. With a visible GPU, CPU runs reuse CUDA wheels. If you hide all GPUs with `CUDA_VISIBLE_DEVICES`, Make selects CPU wheels instead. The simulator, feature construction, statistical analysis and report generation still run on CPU. During training, CuPy keeps XGBoost inputs on the same GPU as the booster. The report's **Training and checkpoint replay** section shows the devices recorded during fitting.

Both modes run the pilot audit, fit both methods, check the saved models, run controls and spatial refits, test transfer and render the English briefing.

### Optional staged run

To check the environment and the small pilot first, run the following sequence (add `DEVICE=gpu` or `DEVICE=cpu` if you want to override auto-detection):

```sh
make setup
make PROFILE=pilot audit
make all
```

Inspect `runs/pilot/ties-1/report.md` after the second command. The pilot covers 240 states, five days, one solar-enabled regime and one seed. Its single test day is suitable for checking the workflow only. `make all` always includes the full study, even if the calling shell sets `PROFILE=pilot`.

### Find the results

| Output | New local run | Versioned reference |
|---|---|---|
| Comparison | `runs/study/ties-1/report.md` | [Report](results/study/report.md) |
| Exact recovery and uncertainty | `runs/study/ties-1/metrics/paired.csv` | [Paired estimates](results/study/metrics/paired.csv) |
| Spatial refits | `runs/study/spatial-refits.csv` | [Refits](results/study/spatial-refits.csv) |
| English briefing | `output/pdf/ieee33-topology.pdf` | [PDF](results/study/ieee33-topology.pdf) |

**`make all` leaves the reference files unchanged.** The input data and weights are generated locally. The tables under `results/` never supply training or test examples. For the default study, check that `runs/study/ties-1/audit/splits.csv` contains 311,040 training, 103,680 validation and 103,680 test observations. Compare the `region=all` rows of both paired tables at 10 and 16 clustered losses. The reference uses the same seeds, but fitted scores can vary with the hardware and numerical libraries.

- `make verify-reference` checks the 38 files listed in [SHA256SUMS](results/study/SHA256SUMS) using `sha256sum`. It works before setup and checks file integrity only.
- `make publish-local` deliberately **replaces** the versioned `results/study/` files with the current full study and generates new checksums. It runs missing study steps locally. It does not commit or upload anything.
- `make history` is a separate [retrospective replay](results/history/README.md) requiring an optional private archive. A fresh checkout needs no archive for the pilot or full study.

### Benchmark a trained classifier

```sh
make benchmark                         # CPU and CUDA when available
make benchmark DEVICE=cpu              # CPU only
make benchmark DEVICE=gpu              # Require CUDA
make benchmark PROFILE=pilot BENCH_STATES=12
```

Run this after both training stages. The command reads the saved checkpoints and test predictions. It never changes the training-device stamp or refits a model. The default `make all` and `make full-study` include this benchmark for the nominal study. In this stage alone, `DEVICE=auto` also times the CPU on GPU hosts. Use an otherwise idle host and run the benchmark separately from any concurrent training.

Look at **end_to_end p95_ms** for a warm, single-request application. The timer starts with a noisy, masked 33-bus observation in host memory and stops when the six probabilities and chosen topology are available there. This covers input preparation, transfers and classification. The separate `model_only` timer starts with device-ready inputs. PI-GMAE uses its topology head. XGBoost uses the best boosting round and computes all 148 features with fixed catalog matrices cached. Feature vectors and predictions are checked against the study outside the timer. State estimation, model loading, network traffic and queues are excluded.

Each fit receives the same 200 sampled test states (or all available if fewer), with all nine meter patterns per state. The five study fits yield 9,000 measured requests per model, device and scope. The seed identifies one deployed fit per request. Each fit gets 50 warm-up calls per method and scope. Wall-clock measurements include CUDA completion, use batch size one and alternate method order. The default sample seed is 2026. Use `BENCH_STATES` to change the number of states.

The latest run replaces `benchmark/` results within the selected run. Start with `runs/study/ties-1/benchmark/report.md`. The same directory contains `summary.csv`, `by-seed.csv`, `by-outage.csv` and per-request `timings.csv.gz`. An existing comparison report is refreshed after measurement. The benchmark can also run before the first report is generated.

### Repeat or reset

`make help` lists the commands. `make -n all` previews the dependency chain. Recursive commands can appear more than once in a dry run. Repeating `make all` reuses current data and model files. It repeats checks and refreshes local reports. A failed stage can be retried with the same command. Changing the training device invalidates cached fits and their dependent results while keeping the simulated inputs. The first run after this upgrade also refreshes older fits without a device record. These outputs share paths, so archive any previous weights you need and let active jobs finish before switching. Other settings such as `MAX_EPOCHS` still require an explicit refit.

| Command | Effect |
|---|---|
| `make clean` | Remove active pilot and study runs, local PDF, temporary files and project caches. Keep `.venv`. |
| `make reset` | Perform the same cleanup and remove the local Python environment. |
| `make clean` followed by `make all` | Regenerate data and refit all models with the installed environment. |

Both cleanup targets preserve `results/`, private archives and logs. They discard locally fitted weights. Run cleanup and training as separate commands. To refit just the nominal neural model with a larger cap, use `MAX_EPOCHS=300 make -W src/graph_model/train.py neural` and then `make all`. Validation stopping still applies. Set `XGB_CONTROL_WORKERS=1` to reduce concurrent auxiliary fits.

## Stages and files

The default profile for individual stages is `study`. For example, `make PROFILE=pilot neural` trains the pilot network and builds its inputs. `make pilot` and `make study` stop at the corresponding base report. `make full-study` includes the controls, refits, transfer tests and PDF. `make all` also checks setup and the pilot.

| Stage | Source under `src/` | Main output or check |
|---|---|---|
| `grid` | `grid/catalog.py` | Six radial candidates, switch vectors and complex bus admittances |
| `profiles` | `profiles/generate.py` | Bus demand, solar and scheduled cuts |
| `powerflow` | `powerflow/simulate.py` | Clean AC states and four Newton reference checks per regime and tree |
| `noise`, `masks` | `meter_noise/`, `missing_data/` | Instrument errors, spatial masks and day partitions |
| `features` | `observations/dataset.py`, `boosting/features.py` | Common visible inputs and candidate-wise residuals |
| `xgboost`, `neural` | `boosting/train.py`, `graph_model/` | Fitted models, training history and test predictions |
| `benchmark` | `benchmark/inference.py`, `benchmark/run.py`, `benchmark/report.py` | Saved-model latency per device, method, seed and outage pattern |
| `evaluate`, `figures`, `report` | `evaluation/`, `figures/`, `reporting/report.py` | Paired metrics, state diagnostics, diagrams and report |
| `verify`, `audit` | `validation/` | Invariants, checkpoint replay, feature controls and five additional paired draws |
| `spatial` | `evaluation/spatial.py` | Refits on three geographic partitions for seed 11 |
| `residual-control` | `graph_model/train.py`, `validation/residual.py` | Seed 11 refit without the power residual penalty |
| `sensitivity` | `sensitivity/`, `validation/sweeps.py` | Frozen-model impedance and net loading sweeps with nominal parity checks |
| `presentation` | `reporting/presentation.py` | Verified nominal study and local English PDF |
| `publish-local` | `reporting/bundle.py` | Explicit update of the Git reference and checksums |

[Run paths](src/settings.py) place the nominal inputs in `runs/study/ties-1/data/`, fitted models in `models/`, individual predictions in `predictions/`, and diagnostics in `metrics/`, `audit/` and `figures/` under the same run. Additional geographic partitions use `runs/study/fold-1/ties-1/` and `runs/study/fold-2/ties-1/`. Alternate `ties-*` directories contain simulated inputs for the frozen-model sweep.

An observation ID indexes `data/manifest.npz`, array `rows`. Its columns are state, mask (−1 for complete), missing count, pattern (0 complete, 1 dispersed, 2 clustered), noise flag and split (0 train, 1 validation, 2 test). State metadata are day, hour, regime and topology (0–5 for A–F). Masks use array indices 0–32 for buses 1–33. Local per-observation predictions are in `predictions/predictions.csv.gz`.

## How to read the experiment

The earlier seven-meter experiment showed a ceiling effect. We kept that condition and added full coverage at 10 and 16 missing meters. These comparisons are exploratory. Start with the clustered results by region, then check the [physical control and reduced feature sets](results/study/audit/ablation.csv), [C/D/E scores](results/study/metrics/cde.csv) and [parameter uncertainty](results/study/metrics/sensitivity.csv). The [retrospective checks](results/history/README.md) use a different data generation run. Keep those numbers separate from the current results.

- The test uses the same electrical states, noise and mask identities for both trained methods and the physical control. Exact accuracy is the mean over fits. A positive gap in percentage points favors XGBoost.
- Each combination of count and pattern has 11,520 test observations per fit. Nine views of each underlying state give 103,680 observations per fit. They share 20 test days. Neither additional masks nor training seeds create new independent days.
- The paired table includes between-run standard deviations and two percentile intervals with 2,000 draws. One resamples whole days for the fitted models. The other also samples training runs independently for each method, preserving each sampled run across all selected days. Five fits give limited evidence about training variability. Neither interval covers model selection, new feeders or new training datasets.
- The two [additional spatial refits](results/study/spatial-refits.csv) use seed 11 and the same dates. Their regions overlap. Treat them as a sensitivity check. All six candidates remain available even when scoring only true C, D and E cases.
- Projected switch F1 measures the ten switch decisions implied by the selected tree. It equals switch accuracy because every tree closes five of the ten switchable branches. [Raw neural F1](results/study/metrics/branch.csv) thresholds individual logits at zero before projection.

## Feeder, operating states and outages

We start from pandapower's `case33bw()` and apply the cumulative changes in Table 1 of [Liu et al., Electronics Letters (2026)](https://doi.org/10.1049/ell2.70637). The added ties use an assumed R = X = 2 Ω each. The table specifies the switching sequence. The tie parameters, profiles, losses and evaluation protocol are local choices. The reported accuracy cannot be compared directly with the paper's F1.

| From | Open | Close | To |
|---|---|---|---|
| Original | — | — | A |
| A | 6–7 | 20–7 | B |
| B | 2–3 | 21–28 | C |
| C | 9–10 | 21–11 | D |
| D | 13–14 | 8–14 | E |
| E | 29–30 | 17–32 | F |

Each candidate is connected and has 33 buses and 32 branches. Missing meters do not disconnect the energized network. All ten switch states are hidden in the main comparison. The auxiliary [two-switch test](results/study/metrics/switch-telemetry.csv) filters the catalog using two known states.

The 100 days × 24 hours × four regimes × six trees yield 57,600 solved states. Days 0–59, 60–79 and 80–99 contribute 311,040 training, 103,680 validation and 103,680 test observations. Each base profile is shared across regimes and trees. P and Q vary independently before cuts, with a 9% daily cycle, daily and hourly Gaussian deviations (5% and 4%) and factors clipped to 0.8–1.2. Q has an independent random phase per bus and day. Solar generation at buses 6, 21 and 31 has 400 kW nameplate per bus and unity power factor. Regime bit 0 enables solar. Bit 1 schedules 20% curtailment of both demands at six buses for two hours. [Active conditions](results/study/audit/operating-conditions.csv) distinguish actual generation and cuts from the scheduled regimes.

A batched constant-PQ AC solver uses pandapower admittances and a 1 p.u. slack. It checks every solution's injection residual and compares four snapshots per tree and regime with pandapower Newton solutions. Injections are positive for generation and stored in per unit. The [minimum voltage audit](results/study/audit/physics.csv) and [power factors](results/study/audit/loads.csv) show that these are synthetic stress conditions. In particular, configurations C through F can have severe undervoltage. Large voltage differences can make some classes easy to distinguish. No operational calibration is implied.

Each state receives independent Gaussian noise with SD 0.002 p.u. on voltage and 1% of nominal local P and Q on injection channels. The substation uses total nominal demand and remains visible. Nine views share that realization, one complete and two patterns at each of 3, 7, 10 and 16 missing meters. Noise-free measurements form a separate control. Regimes can share underlying clean states during inactive hours. Audits check exact noisy-vector duplicates and separation by day.

A mask depends on the day, hour and geographic split, independently of topology. Clusters grow by nearest distance or a random adjacent frontier on reference tree A. Connectivity can differ on the actual tree. Dispersed losses span at least three sections and hide the same number of solar sites as the paired cluster. Clustered training masks exclude both validation centers and the test cores. Validation clusters exclude the test cores. Larger test clusters can extend into shared territory. Dispersed and auxiliary training masks can include any load bus.

| Split | Validation centers | Clustered test centers | Training seeds |
|---|---|---|---|
| 0 | 13, 22, 25, 28 | 14–18 and 29–33 | 11, 23, 37, 53, 71 |
| 1 | 13, 25, 32, 33 | 14–18 and 19–22 | 11 |
| 2 | 17, 18, 25, 28 | 19–22 and 29–33 | 11 |

## Model differences

**Adapted PI-GMAE.** Three eight-head encoder layers and one eight-head state layer use width 64, known bus identities, local self-loops and the 27 permanent branches. The permanent edges form six components. Both heads receive a pooled global representation. The state decoder imputes hidden P and Q, retains visible injections and performs eight fixed-point iterations separately on each radial tree. Training averages candidate phasors with soft weights. Inference returns only the highest-scoring tree and its phasors. A differentiable admittance operator with sigmoid branch weights is used for the training residual and can have cyclic support internally. It is never returned as an energized network.

Training uses switch BCE, supervised candidate cross-entropy, voltage reconstruction after independently masking each visible load bus with probability 0.12, visible-voltage anchoring and a normalized smooth L1 power residual. The power scale is nominal apparent power per bus with a 0.002 p.u. floor and a separate substation scale. The [power-penalty control](results/study/audit/residual-control.csv) retains the solver and voltage objectives. [State errors](results/study/metrics/state.csv) compare against clean AC states, excluding the substation. [Hidden endpoints](results/study/metrics/endpoints.csv) test whether estimates at buses 18 and 33 vary when their local components are fully masked.

**XGBoost.** The 148 inputs comprise 99 meter values, 37 endpoint voltage differences and 12 voltage-fit statistics. Four AC iterations per candidate use measured injections where available and nominal demand at missing buses. The physical control selects the smallest mean absolute mismatch. The tree model receives all six means and maxima. The auxiliary fits default to one worker on CUDA or two on CPU, with four host threads per fit. The [feature ablation](results/study/audit/ablation.csv) removes groups in stages and includes a shuffled-label check. A second [negative control](results/study/audit/permutation.csv) independently permutes training and validation labels for ten runs, keeping test labels intact. These systems use different physical information at inference.

Both pipelines select by full validation topology log loss with accuracy as a tie-breaker. XGBoost compares four settings on seed 11 and reuses the selected hyperparameters, stopping each fit separately after 30 rounds without improvement, up to 900 rounds. Neural training visits every row once per epoch in batches of 1,152 (pilot 96). The lowest log loss sets the checkpoint. Improvements of more than 0.00025 reset patience. Six stale epochs halve the learning rate and twelve stop training, with a default cap of 140 epochs. Only training observations determine normalization.

## Transfer tests

The five tie scales are 0.5, 0.75, 1, 1.25 and 1.5. In the **unknown** case, the physical rule and XGBoost keep the original admittances. In the **known** case their residuals use the new admittances. The neural classification head uses no impedance input at inference. Its classification is identical for these two assumptions at a fixed actual scale. These are topology tests with frozen weights. The separate [loading sweep](results/study/metrics/loading.csv) scales net P and Q including solar to 100%, 70% and 40%, solves the new state and keeps meter noise, imputation and fitted models fixed. Neither sweep estimates the effect of retraining at each operating point.
