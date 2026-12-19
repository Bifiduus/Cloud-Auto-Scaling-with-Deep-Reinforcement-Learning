# Cloud Auto-Scaling with Deep Reinforcement Learning

M2 Artificial Intelligence final project (2026–2027) — Jonas Keller, Loïc Thin.

A DQN controller decides, every 5 simulated minutes, whether to add, remove or keep cloud servers,
and is compared with non-learning baselines on synthetic workloads.

## Repository layout

| Path | Content |
|---|---|
| `cloud_autoscaling/` | code: simulator, baselines, DQN, training/evaluation scripts |
| `cloud_autoscaling/README.md` | original starter-kit description (environment, API, observation, actions) |
| `report/` | report: `main.pdf` and its LaTeX source `main.tex` |
| `assignment.pdf` | project statement |

## Setup

Python 3.11 or 3.12. All commands below are run from `cloud_autoscaling/`.

```bash
cd cloud_autoscaling
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest -q                  # simulator and experiment tests
```

## Project files

| File | Role |
|---|---|
| `environment/env.py`, `environment/workload.py` | Gymnasium simulator and the three synthetic demand profiles (`daily`, `volatile`, `shifted_peak`) |
| `agents/base.py` | `Policy` and `LearningPolicy` interfaces |
| `agents/baselines.py` | fixed-capacity, reactive threshold, random, and our trend-based `PersonalPolicy` (thresholds tuned for each profile) |
| `agents/dqn.py` | DQN: experience replay, target network, epsilon-greedy, save/load |
| `agents/networks.py` | MLP Q-network |
| `agents/replay_buffers.py` | uniform and prioritized replay buffers |
| `train.py` | training loop (one episode = one simulated day of 288 steps) |
| `eval.py` | greedy evaluation (epsilon = 0) on fixed seeds |
| `utils/seeding.py` | training, validation and evaluation seeds |
| `utils/config.py` | YAML configuration loading/saving |
| `config/dqn.yaml` | main DQN configuration |
| `config/dqn_reduced.yaml` | DQN configuration with the reduced observation (Part C) |
| `config/dqn_gamma05.yaml`, `config/dqn_gamma09.yaml` | main configuration with `gamma` = 0.5 or 0.9 (Part D) |
| `config/dqn_switch01.yaml`, `config/dqn_switch03.yaml` | main configuration trained with a switch cost of 0.1 or 0.3 (Part D) |
| `config/dqn_test.yaml` | same configuration with 5 training days, for quick tests |
| `scripts/run_experiments.py` | runs baselines and/or DQN (train, save, evaluate) for one scenario |
| `scripts/plot_results.py` | learning curves and LaTeX comparison table from the CSV outputs |
| `scripts/plot_traces.py` | step-by-step traces of one day: DQN against a baseline, or two DQNs (Part C) |
| `scripts/tune_thresholds.py` | grid search of the `PersonalPolicy` thresholds on the validation seeds |
| `tests/test_cloud_env.py` | simulator invariants |
| `tests/test_experiments.py` | DQN and protocol checks: TD target, validation, save/load, seeds, Part D configurations |

## Seeds

Defined in `cloud_autoscaling/utils/seeding.py`:

- **Training seeds** (independent DQN runs): 42, 123, 456.
- **Validation seeds** (greedy evaluation during training): 500–504 (`daily`), 600–604 (`volatile`), 700–704 (`shifted_peak`).
- **Evaluation seeds** (shared by all controllers): 1000–1009 (`daily`), 2000–2009 (`volatile`), 3000–3009 (`shifted_peak`).


Training, validation and evaluation seeds are disjoint. Every controller is evaluated on exactly the same workloads.

## Usage

The results used in the report (CSV files, figures, tables) are provided in `cloud_autoscaling/results/`.

The trained models (`.pt`) are not included because of their size. Run the training commands below to create them
before using `plot_traces.py` or `--load_dir`. These commands overwrite the provided results.

### Quick test (5 training days, a few seconds per run)

```bash
python scripts/run_experiments.py --method all --scenario daily \
    --config config/dqn_test.yaml --output_dir results/test/daily
python scripts/plot_results.py --input_dir results/test/daily --scenario daily \
    --dqn_name dqn_test --smooth 1
```

### Part A: tune the thresholds of `PersonalPolicy`

```bash
python scripts/tune_thresholds.py --output_dir results/tuned
```

The selected values are already stored in `PERSONAL_THRESHOLDS` (`agents/baselines.py`): this command is only
needed to check them or to tune again.

### Part B: train and evaluate on each scenario

```bash
for s in daily volatile shifted_peak; do
    python scripts/run_experiments.py --method all --scenario $s \
        --config config/dqn.yaml --output_dir results/$s
    python scripts/plot_results.py --input_dir results/$s --scenario $s
done
```

### Part C: train and evaluate on each scenario with reduced observation

Compares the full and reduced observations, and tests generalization to unseen workloads.
The full-observation models are those trained on `daily` in Part B (`results/daily`).

Train the reduced-observation models on `daily`:

```bash
python scripts/run_experiments.py --method all --scenario daily \
    --config config/dqn_reduced.yaml --output_dir results/reduced/daily
python scripts/plot_results.py --input_dir results/reduced/daily --scenario daily \
    --dqn_name dqn_mlp_reduced
```

Evaluate the `daily` models on the two other scenarios, without retraining:

```bash
for s in volatile shifted_peak; do
    # full observation
    python scripts/run_experiments.py --method all --scenario $s \
        --config config/dqn.yaml --load_dir results/daily --train_scenario daily \
        --output_dir results/daily_to_$s
    python scripts/plot_results.py --input_dir results/daily_to_$s --scenario $s

    # reduced observation
    python scripts/run_experiments.py --method all --scenario $s \
        --config config/dqn_reduced.yaml --load_dir results/reduced/daily --train_scenario daily \
        --output_dir results/reduced/daily_to_$s
    python scripts/plot_results.py --input_dir results/reduced/daily_to_$s --scenario $s \
        --dqn_name dqn_mlp_reduced
done
```

Here `plot_results.py` only writes the LaTeX table: there are no learning curves without training.

### Part D: influence of the discount factor and of the switch cost

Each configuration changes a single factor of `config/dqn.yaml`. The reference (`gamma` = 0.99, switch cost = 0.04)
is the `daily` run of Part B.

```bash
for c in gamma05 gamma09 switch01 switch03; do
    python scripts/run_experiments.py --method all --scenario daily \
        --config config/dqn_$c.yaml --output_dir results/$c
    python scripts/plot_results.py --input_dir results/$c --scenario daily --dqn_name dqn_$c
done
```

We also train with a switch cost of 0.1 on `volatile`. This extra run seems relevant because it is the profile where
the DQN of Part B changes its configuration most often, and where this number varies most between training seeds:

```bash
python scripts/run_experiments.py --method all --scenario volatile \
    --config config/dqn_switch01.yaml --output_dir results/switch01_volatile
python scripts/plot_results.py --input_dir results/switch01_volatile --scenario volatile --dqn_name dqn_switch01
```

`training.switch_cost` only changes the reward used for training. The final evaluation always uses the default
switch cost (0.04), so the evaluation tables use the same metrics as in Part B. The rewards and costs of the
training and validation curves use the modified switch cost: do not compare them with the baselines.

### What the scripts do and their options

For each scenario, `run_experiments.py`:

1. evaluates the baselines on the evaluation seeds;
2. for each training seed, trains a DQN, saves it, and evaluates it greedily on the same evaluation seeds.

Options of `scripts/run_experiments.py`:

| Option | Required | Description |
|---|---|---|
| `--method` | yes | `baselines` (evaluate the baselines only), `dqn` (train/load and evaluate the DQN only) or `all` (both) |
| `--scenario` | yes | `daily`, `volatile` or `shifted_peak`; one scenario per run |
| `--output_dir` | yes | folder for CSV files, saved models and `config.yaml` (created if missing; existing files are overwritten) |
| `--config` | with `dqn` / `all` | YAML configuration of the DQN (e.g. `config/dqn.yaml`) |
| `--load_dir` | no | folder containing saved `.pt` models: load them instead of training (see below) |
| `--train_scenario` | no | scenario the loaded models were trained on (default: same as `--scenario`); only used with `--load_dir` |

Options of `scripts/plot_results.py`:

| Option | Required | Description |
|---|---|---|
| `--input_dir` | yes | folder written by `run_experiments.py` |
| `--scenario` | yes | scenario of the results to plot |
| `--dqn_name` | no | must match `experiment.name` in the config used for training (default: `dqn_mlp`) |
| `--smooth` | no | moving-average window in days for the learning curves (default: 5; `1` = no smoothing) |

We use smooth to have more readable graphs. For true debugging, put it to 1.
Use one `--output_dir` per experiment: `config.yaml` is overwritten at each run.

`plot_traces.py` replays one evaluation day with two controllers on the same workload, and plots the demand,
the active and pending servers, the queue and the actions. It needs trained models, but does not train anything.

```bash
# Part B: DQN against a baseline
python scripts/plot_traces.py --input_dir results/daily --scenario daily

# Part C: full against reduced observation, trained on daily and shown on shifted_peak
python scripts/plot_traces.py --input_dir results/daily --compare_dir results/reduced/daily \
    --train_scenario daily --scenario shifted_peak --output_dir results/traces
```

Options of `scripts/plot_traces.py`:

| Option | Required | Description |
|---|---|---|
| `--input_dir` | yes | folder of the trained DQN (`config.yaml` and `.pt` files) |
| `--scenario` | yes | scenario of the displayed day |
| `--train_scenario` | no | scenario the DQN was trained on (default: same as `--scenario`) |
| `--baseline` | no | `personal` (default), `threshold` or `fixed5`; ignored with `--compare_dir` |
| `--compare_dir` | no | folder of a second DQN, shown instead of the baseline |
| `--train_seed` | no | training seed of the displayed DQN (default: 42) |
| `--eval_seed` | no | workload seed (default: first evaluation seed of the scenario) |
| `--output_dir` | no | where to write the figure (default: `--input_dir`) |

### Re-evaluate saved models without retraining

Example with daily :

```bash
python scripts/run_experiments.py --method dqn --scenario daily --config results/daily/config.yaml \
    --output_dir results/daily_reeval --load_dir results/daily
```

Use the same configuration as for training, so that the network architecture matches the saved weights.

## Outputs

Written in `--output_dir`:

| File | Content |
|---|---|
| `eval_baselines_<scenario>.csv` | baselines, one row per evaluation episode |
| `eval_<policy>_<scenario>.csv` | one baseline only |
| `train_<name>_<scenario>.csv` | DQN training, one row per (training seed, day); the `val_*` columns (greedy validation) are filled every `training.eval_every` days |
| `eval_<name>_<scenario>.csv` | DQN greedy evaluation, one row per (training seed, evaluation seed) |
| `<name>_seed<s>_<scenario>.pt` | saved DQN (weights, target network, optimizer, replay buffer, RNG states) |
| `config.yaml` | copy of the configuration used |
| `training_curves_<name>_<scenario>.png` | ε-greedy training: mean ± std over training seeds, moving average |
| `validation_curves_<name>_<scenario>.png` | greedy validation (ε = 0) on the validation seeds: mean ± std over training seeds, not smoothed |
| `table_<name>_<scenario>.tex` | LaTeX comparison table (fragment, to `\input` in the report) |

Metrics: cumulative reward, cumulative server cost, drop rate (dropped / arrived requests)
and number of valid scaling operations (`switches`).

In the LaTeX table, baselines are reported as mean (std) over the 10 evaluation episodes;
the DQN as the mean over all training seeds × evaluation episodes, with the std between training runs.

### Preview a LaTeX table alone

Example with daily :

```bash
cd results/daily
pdflatex -interaction=nonstopmode -jobname=preview '\documentclass{article}\usepackage{booktabs}\usepackage{float}\begin{document}\input{table_dqn_mlp_daily.tex}\end{document}'
```

## Report

```bash
cd report
latexmk -pdf main.tex
```