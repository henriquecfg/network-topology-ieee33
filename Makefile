# Stage outputs live under runs/<profile>/ties-<scale>. Requires GNU Make 4.3+.
.DEFAULT_GOAL := help
.DELETE_ON_ERROR:
PROFILE ?= study
TIE_SCALE ?= 1
FOLD ?= 0
DEVICE ?= auto
HISTORY_ROOT ?= runs/pre-review/study
export PROFILE TIE_SCALE FOLD DEVICE HISTORY_ROOT
export PYTHONPATH := src
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 4
PY := .venv/bin/python
# Shared directory locks allow parallel experiments and prevent concurrent cleanup.
JOB := flock -s . $(PY)
UV ?= $(or $(shell command -v uv),$(wildcard $(HOME)/.local/bin/uv),uv)
# nvidia-smi still lists GPUs hidden from the CUDA runtime.
NVIDIA := $(shell nvidia-smi -L 2>/dev/null | grep -q '^GPU [0-9]' && echo gpu)
ifneq ($(origin CUDA_VISIBLE_DEVICES),undefined)
  ifeq ($(filter-out -1,$(CUDA_VISIBLE_DEVICES)),)
    NVIDIA :=
    ifneq ($(filter cuda gpu,$(DEVICE)),)
      $(error DEVICE=$(DEVICE) requires a visible GPU. Check CUDA_VISIBLE_DEVICES)
    endif
  endif
endif
ifeq ($(DEVICE),auto)
  COMPUTE := $(or $(NVIDIA),cpu)
else ifneq ($(filter cuda gpu,$(DEVICE)),)
  COMPUTE := gpu
else ifeq ($(DEVICE),cpu)
  COMPUTE := cpu
else
  $(error DEVICE must be auto, cpu, gpu or cuda)
endif
PROFILE_DIR := runs/$(PROFILE)$(if $(filter 0,$(FOLD)),,/fold-$(FOLD))
RUN := $(PROFILE_DIR)/ties-$(TIE_SCALE)
# Reuse CUDA wheels for explicit CPU runs on GPU hosts. With no visible
# GPU, XGBoost 3.4.1 needs the CPU wheel even for CPU evaluation metrics.
WHEELS := $(if $(and $(NVIDIA),$(wildcard .venv/.ready-gpu)),gpu,$(COMPUTE))
ENV := .venv/.ready-$(WHEELS)
COMMON := src/settings.py
TORCH_INDEX ?= https://download.pytorch.org/whl/$(if $(filter gpu,$(WHEELS)),cu130,cpu)
XGBOOST_PKG := $(if $(filter gpu,$(WHEELS)),xgboost==3.4.1 cupy-cuda13x==14.2.0,xgboost-cpu==3.4.1)
XGBOOST_ALT := $(if $(filter gpu,$(WHEELS)),xgboost-cpu,xgboost)
DEVICE_STAMP := $(RUN)/models/training-device.txt
TREE_SRC := src/boosting/train.py src/boosting/backend.py
SEEDS := $(if $(or $(filter pilot,$(PROFILE)),$(filter-out 0,$(FOLD))),11,11 23 37 53 71)
BOOST := $(RUN)/predictions/boosting.npz $(RUN)/models/xgboost/boosting-search.json $(foreach s,$(SEEDS),$(RUN)/models/xgboost/xgboost-$(s).ubj)
NEURAL := $(RUN)/predictions/neural.npz $(RUN)/models/pi-gmae/neural-history.json $(foreach s,$(SEEDS),$(RUN)/models/pi-gmae/pi-gmae-$(s).pt)
METRICS := $(addprefix $(RUN)/metrics/,metrics.csv paired.csv contrasts.csv accuracy.csv conditions.csv confusion.csv \
           regions.csv concentrated-regions.csv seeds.csv cde.csv voltage.csv state.csv endpoints.csv branch.csv switch-telemetry.csv) $(RUN)/predictions/predictions.csv.gz
REPLAY := $(addprefix $(RUN)/audit/,splits.csv physics.csv checkpoints.csv operating-conditions.csv mask-coverage.csv)
PROTOCOL := $(RUN)/audit/spatial.csv $(RUN)/audit/loads.csv
CONTROLS := $(RUN)/audit/ablation.csv $(RUN)/audit/fresh-masks.csv $(RUN)/audit/permutation.csv

.PHONY: all help setup grid profiles powerflow noise masks features xgboost neural evaluate figures report pilot study sensitivity verify audit clean reset verify-reference
all: setup
	$(MAKE) PROFILE=pilot FOLD=0 TIE_SCALE=1 audit
	$(MAKE) PROFILE=study FOLD=0 TIE_SCALE=1 full-study
	@echo "Comparison report: runs/study/ties-1/report.md"
	@echo "Latency report: runs/study/ties-1/benchmark/report.md"
	@echo "English briefing: output/pdf/ieee33-topology.pdf"
	@echo "Reference files in results/study are unchanged."

help:
	@echo "End to end:  make all [DEVICE=auto|gpu|cpu] (local outputs only)"
	@echo "Quick test:  make PROFILE=pilot audit [DEVICE=auto|gpu|cpu]"
	@echo "Full study:  make full-study [DEVICE=auto|gpu|cpu] (skip the pilot)"
	@echo "Setup:       make setup [DEVICE=auto|gpu|cpu] [TORCH_INDEX=...]"
	@echo "Simulation:  make grid profiles powerflow"
	@echo "Telemetry:   make noise masks features"
	@echo "Training:    make xgboost neural"
	@echo "Latency:     make benchmark [DEVICE=auto|gpu|cpu] [BENCH_STATES=200] (saved models only)"
	@echo "Results:     make evaluate figures report verify"
	@echo "Audit:       make audit (checkpoint replay, feature ablation, label permutations, fresh masks)"
	@echo "Robustness:  make sensitivity (known and unknown tie impedances)"
	@echo "Spatial:     make spatial (seed 11 across three geographic splits)"
	@echo "Controls:    make residual-control (remove power penalty, seed 11)"
	@echo "Archive:     make history HISTORY_ROOT=/path/to/pre-review/study (optional)"
	@echo "Briefing:    make presentation (English PDF)"
	@echo "Snapshot:    make publish-local (replace the tracked results/study snapshot)"
	@echo "Integrity:   make verify-reference (check the tracked snapshot)"
	@echo "Clean:       make clean (remove active runs, local PDF and caches, keep .venv)"
	@echo "Reset:       make reset (same as clean, also remove the project .venv)"

# 00 · Environment
setup: $(ENV)
	$(UV) pip check --python $(PY)
	$(JOB) -m validation.device
$(ENV): requirements.txt .python-version
	$(UV) venv --allow-existing --python $(shell cat .python-version) .venv
	rm -f .venv/.ready .venv/.ready-$(if $(filter gpu,$(WHEELS)),cpu,gpu)
	$(UV) pip uninstall --python $(PY) $(XGBOOST_ALT)
	$(UV) pip install --python $(PY) -r requirements.txt
	$(UV) pip install --python $(PY) $(XGBOOST_PKG)
	$(UV) pip install --python $(PY) $(if $(wildcard $@),,--reinstall-package torch) 'torch==2.14.1' --index-url $(TORCH_INDEX)
	touch $@

# 01–03 · Feeder, time profiles and physical states
grid: $(RUN)/data/catalog.npz
profiles: $(RUN)/data/profiles.npz
powerflow: $(RUN)/data/states.npz
$(RUN)/data/catalog.npz: src/grid/catalog.py $(COMMON) | $(ENV)
	$(JOB) -m grid.catalog
$(RUN)/data/profiles.npz: src/profiles/generate.py $(RUN)/data/catalog.npz
	$(JOB) -m profiles.generate
$(RUN)/data/states.npz: src/powerflow/simulate.py $(RUN)/data/profiles.npz
	$(JOB) -m powerflow.simulate

# 04–06 · Instrument noise, spatial outages and boosted-tree features
noise: $(RUN)/data/noise.npz
masks: $(RUN)/data/manifest.npz
features: $(RUN)/data/features.npz
$(RUN)/data/noise.npz: src/meter_noise/generate.py $(RUN)/data/states.npz
	$(JOB) -m meter_noise.generate
$(RUN)/data/manifest.npz: src/missing_data/generate.py $(RUN)/data/states.npz
	$(JOB) -m missing_data.generate
OBS := src/observations/dataset.py $(RUN)/data/noise.npz $(RUN)/data/manifest.npz
$(RUN)/data/features.npz: src/boosting/features.py $(OBS)
	$(JOB) -m boosting.features

# 07–08 · Independent training jobs
# Resolve the runtime device even when model files exist. Only an actual
# change advances this prerequisite, leaving the simulated data reusable.
.PHONY: check-device
$(DEVICE_STAMP): check-device | $(ENV)
	@$(JOB) -m validation.device --stamp $@

xgboost: $(BOOST)
neural: $(NEURAL)
$(BOOST) &: $(DEVICE_STAMP) $(TREE_SRC) $(RUN)/data/features.npz
	$(JOB) -m boosting.train
$(NEURAL) &: $(DEVICE_STAMP) src/graph_model/network.py src/graph_model/train.py $(OBS)
	$(JOB) -m graph_model.train

# 09–11 · Matched evaluation, network diagrams and report
evaluate: $(METRICS)
verify: $(RUN)/report.md
	$(JOB) -m validation.check
figures: $(RUN)/figures/topology.png $(RUN)/figures/distributed.png $(RUN)/figures/concentrated.png
$(METRICS) &: src/evaluation/compare.py src/evaluation/state.py src/evaluation/uncertainty.py $(BOOST) $(NEURAL)
	$(JOB) -m evaluation.compare
$(RUN)/figures/topology.png $(RUN)/figures/distributed.png $(RUN)/figures/concentrated.png &: src/figures/topology.py $(RUN)/data/manifest.npz
	$(JOB) -m figures.topology
report: $(RUN)/report.md $(RUN)/figures/accuracy.png $(RUN)/figures/regional-accuracy.png
$(RUN)/report.md $(RUN)/figures/accuracy.png $(RUN)/figures/regional-accuracy.png &: src/reporting/report.py $(METRICS) $(REPLAY) $(PROTOCOL) $(RUN)/figures/topology.png $(RUN)/figures/distributed.png $(RUN)/figures/concentrated.png
	$(JOB) -m reporting.report

# 12 · Replay saved models and run optional diagnostics
$(PROTOCOL) &: src/validation/protocol.py $(RUN)/data/manifest.npz
	$(JOB) -m validation.protocol
$(REPLAY) &: src/validation/audit.py $(BOOST) $(NEURAL)
	$(JOB) -m validation.audit
$(RUN)/audit/permutation.csv: src/validation/permutation.py $(DEVICE_STAMP) $(TREE_SRC) $(RUN)/data/features.npz
	$(JOB) -m validation.permutation
$(RUN)/audit/ablation.csv: src/validation/ablation.py $(BOOST)
	$(JOB) -m validation.ablation
$(RUN)/audit/fresh-masks.csv: src/validation/resample.py src/validation/audit.py $(NEURAL) $(BOOST)
	$(JOB) -m validation.resample
audit: report $(CONTROLS)
	$(JOB) -m validation.controls
	$(JOB) -m reporting.report
	$(JOB) -m validation.check

pilot:
	$(MAKE) PROFILE=pilot report
study:
	$(MAKE) PROFILE=study report
.PHONY: spatial history diagnostics
diagnostics: $(PROTOCOL) $(CONTROLS) $(REPLAY)
history:
	@test -f "$(HISTORY_ROOT)/ties-1/data/catalog.npz" || { echo "The optional archive is missing. See results/history/README.md or set HISTORY_ROOT=/path/to/pre-review/study."; exit 1; }
	$(MAKE) $(ENV)
	PROFILE=study FOLD=0 TIE_SCALE=1 $(JOB) -m validation.historical

# Alternate physical states never replace the catalog used by the frozen pipelines.
SCALES := 0.5 0.75 1.25 1.5
.PHONY: sweeps
ifeq ($(TIE_SCALE),1)
sensitivity: report
	$(MAKE) sweeps
	$(JOB) -m reporting.report

sweeps: $(RUN)/metrics/paired.csv $(RUN)/metrics/sensitivity.csv $(RUN)/metrics/loading.csv
	$(JOB) -m validation.sweeps

# The nominal comparison can start without any alternate data directories.
# Both inputs have a rule for each scale, so make -n can plan a clean build.
ALTERNATE := $(foreach scale,$(SCALES),$(addprefix $(PROFILE_DIR)/ties-$(scale)/data/,manifest.npz noise.npz))
$(PROFILE_DIR)/ties-%/data/manifest.npz $(PROFILE_DIR)/ties-%/data/noise.npz &: $(COMMON) src/grid/catalog.py src/profiles/generate.py src/powerflow/simulate.py src/missing_data/generate.py src/meter_noise/generate.py
	$(MAKE) TIE_SCALE=$* masks noise

$(RUN)/metrics/sensitivity.csv: src/sensitivity/compare.py src/validation/audit.py $(BOOST) $(NEURAL) $(ALTERNATE)
	$(JOB) -m sensitivity.compare
$(RUN)/metrics/loading.csv: src/sensitivity/loading.py src/validation/audit.py $(BOOST) $(NEURAL)
	$(JOB) -m sensitivity.loading
else
sensitivity sweeps:
	@echo "Sensitivity uses the nominal checkpoints. Run make sensitivity TIE_SCALE=1."
	@exit 1
endif

# The companion control keeps the same graph architecture and radial state solver.
.PHONY: residual-control publish-local
residual-control: $(RUN)/audit/residual-control.csv
$(RUN)/data/no-residual.npz &: $(DEVICE_STAMP) src/graph_model/network.py src/graph_model/train.py $(OBS)
	$(JOB) -c "from graph_model.train import train; train(physics=False)"
$(RUN)/audit/residual-control.csv: src/validation/residual.py $(RUN)/data/no-residual.npz $(NEURAL)
	$(JOB) -m validation.residual

spatial:
	@for f in 0 1 2; do $(MAKE) TIE_SCALE=1 FOLD=$$f report verify || exit 1; done
	$(JOB) -m evaluation.spatial

# Measure existing checkpoints without changing the training device or invoking fits.
.PHONY: benchmark
benchmark: | $(ENV)
	OMP_NUM_THREADS=1 $(JOB) -m benchmark.run
	@if test "$(RUN)/report.md" -nt "$(RUN)/predictions/boosting.npz" && \
	    test "$(RUN)/report.md" -nt "$(RUN)/predictions/neural.npz"; then \
	    $(JOB) -m reporting.report; fi

# 13 · Research briefing, always drawn from the nominal study
.PHONY: presentation
presentation:
	$(MAKE) PROFILE=study TIE_SCALE=1 FOLD=0 sensitivity
	$(MAKE) PROFILE=study TIE_SCALE=1 FOLD=0 verify
	PROFILE=study TIE_SCALE=1 FOLD=0 $(JOB) -m reporting.presentation
	@echo "English briefing: output/pdf/ieee33-topology.pdf"

# Keep local reproductions separate from the reference files tracked by Git.
.PHONY: full-study
full-study:
	$(MAKE) PROFILE=study FOLD=0 TIE_SCALE=1 audit
	$(MAKE) PROFILE=study FOLD=0 TIE_SCALE=1 spatial
	$(MAKE) PROFILE=study FOLD=0 TIE_SCALE=1 residual-control
	$(MAKE) PROFILE=study FOLD=0 TIE_SCALE=1 benchmark
	$(MAKE) presentation

publish-local: full-study
	PROFILE=study TIE_SCALE=1 FOLD=0 $(JOB) -m reporting.bundle
	$(MAKE) verify-reference

verify-reference:
	cd results/study && sha256sum --check --quiet SHA256SUMS
	@echo "Verified the results/study snapshot."

# 14 · Cleanup (only reset removes the local Python environment)
clean reset:
	@flock -xn . sh -ec 'test -f src/settings.py && test -f .python-version || exit 1; \
		rm -rf runs/pilot runs/study output/pdf/ieee33-topology.pdf tmp .ruff_cache; \
		find src -type d -name __pycache__ -prune -exec rm -rf {} +; \
		if [ "$@" = reset ] && [ -f .venv/pyvenv.cfg ]; then rm -rf .venv; fi' \
		|| { echo "Cleanup failed or experiments are active. Retry after they finish."; exit 1; }
