# Dynamic Incentive-FedGreen Experiments

This directory contains the experiment prototype for the paper mechanism
Dynamic Incentive-FedGreen. It extends the original FedGreen/FjORD training
loop with dynamic carbon intensity, client private cost, data value, green
payment, individual rationality filtering, budget filtering, and fairness
compensation.

## Example Runs

Run all paper baselines with matched dataset, split, seed, rounds, and shared
hyper-parameters:

```bash
python run_incentive_benchmark_suite.py \
    --datasets emnist,cifar10,cifar100,femnist \
    --seeds 1234,2024,3407,45231,9876 \
    --n_rounds 100 \
    --device cuda \
    --experiment_name main_four_dataset_baselines \
    --results_root experiment_results \
    --output_dir experiment_analysis
```

Use `--dry_run` to print the exact commands without launching training. Extra
arguments after `--` are forwarded to every `run_experiment.py` call.

## FEMNIST Data Preparation

FEMNIST uses the LEAF/NIST writer split and must be downloaded before running
`run_experiment.py femnist ...`. In Git Bash or WSL, run:

```bash
cd /c/Users/Hao/Documents/Codex/Dynamic-Incentive-FedGreen/DIFG/data/femnist
bash preprocess.sh
python generate_data.py \
    --s_frac 1.0 \
    --tr_frac 0.8 \
    --train_tasks_frac 1.0 \
    --seed 12345
```

For a smaller local check before full experiments:

```bash
python generate_data.py \
    --s_frac 0.2 \
    --tr_frac 0.8 \
    --train_tasks_frac 1.0 \
    --seed 12345
```

Generation succeeds when `all_data/train/task_*/train.pt` and
`all_data/train/task_*/test.pt` are present.

Run the main incentive mechanism:

```bash
python run_experiment.py emnist Incentive-FedGreen \
    --n_learners 1 \
    --n_rounds 100 \
    --bz 64 \
    --lr 0.05 \
    --lr_scheduler multi_step \
    --log_freq 1 \
    --device cuda \
    --optimizer sgd \
    --seed 1234 \
    --sampling_rate 0.1 \
    --incentive_alpha 1.0 \
    --incentive_beta 0.5 \
    --round_budget 100 \
    --results_root experiment_results
```

Run the fairness-corrected mechanism:

```bash
python run_experiment.py emnist Fair-Incentive-FedGreen \
    --n_learners 1 \
    --n_rounds 100 \
    --bz 64 \
    --lr 0.05 \
    --device cuda \
    --optimizer sgd \
    --seed 1234 \
    --sampling_rate 0.1 \
    --incentive_alpha 1.0 \
    --incentive_beta 0.5 \
    --incentive_gamma 0.5 \
    --round_budget 100 \
    --results_root experiment_results
```

## Mechanisms

- `FedAvg-Random`: random client selection with fixed full model size.
- `FjORD`: random selection with ordered-dropout model size.
- `FedGreen`: carbon-aware model-size adaptation without payment.
- `LowCarbon-First`: selects lower-carbon clients first.
- `DataValue-First`: selects higher-value data clients first.
- `CarbonAware-Selection`: uses green contribution ranking without payment.
- `Incentive-FedGreen`: green payment, individual rationality, budget filtering.
- `Fair-Incentive-FedGreen`: adds fairness compensation.

## Ablations

Use `--ablation` with one of:

- `no_carbon_penalty`
- `no_data_reward`
- `no_individual_rationality`
- `no_fairness`
- `fixed_model_size`
- `fixed_carbon`

## Outputs

Each experiment entrypoint creates a timestamped batch folder under
`--results_root`, for example
`experiment_results/20260606-153012_benchmark_suite/`. Every single run inside
that batch writes a unique folder derived from the run parameters, for example
`experiment_results/20260606-153012_benchmark_suite/emnist_Incentive-FedGreen_Incentive-FedGreen_seed1234_a1.0_b0.5_g0.0_budget100.0_sr0.1_none_periodic_grouped_grouped_rank`.
Overlong run folder names are compacted with a hash on Windows while full
parameters remain available in the CSV metadata columns.
This prevents runs with different dataset, method, mechanism, `alpha`, `beta`,
`gamma`, budget, sampling rate, ablation, carbon mode, cost mode, availability
mode, or selection rule from overwriting each other. If the exact same
configuration is run again, the code appends a `_repeatNNN_YYYYMMDD-HHMMSS`
suffix and preserves the older data.

Use `--experiment_name beta_sensitivity` to make the batch folder easier to
identify. The batch entrypoint also writes analysis outputs to the matching
folder under `--output_dir`, for example
`experiment_analysis/20260606-153012_beta_sensitivity/`.

- `global_rounds.csv`: round-level accuracy, carbon, payment, welfare, fairness.
- `client_rounds.csv`: client-level availability, selection, `d_i`, `g_i`, `c_i`, `p_i`, payment, utility, carbon.
- `summary.csv`: final accuracy, total carbon, carbon per accuracy, payment, welfare, participation Gini.
- `_tensorboard/`: TensorBoard event logs for runs in the same batch. Default
  log folder names use a short hash to avoid long Windows paths. If
  `--logs_root` is provided, logs are still written into a child folder named by
  the unique `result_id`.

Analyze all runs and generate property-validation figures:

```bash
python analyze_incentive_results.py \
    --results_root experiment_results/20260606-153012_beta_sensitivity \
    --output_dir experiment_analysis \
    --analysis_group 20260606-153012_beta_sensitivity
```

If `--analysis_group` is omitted and `--results_root` points to one experiment
batch folder, the analysis script uses that batch folder name automatically.
Repeated analysis runs preserve older outputs by appending a repeat suffix.

The analysis script produces Spearman correlations for the 4.6 properties and
figures for `g_i` vs `p_i`, `d_i` vs `p_i`, carbon curves, accuracy curves, and
participation Gini curves. It also saves aggregate tables for all runs, beta
sensitivity, gamma fairness sensitivity, and per-client participation counts.
It also generates paper-facing comparison figures including accuracy-carbon
Pareto scatter plots and bar charts for final accuracy, total carbon, carbon per
accuracy, total payment, and participation Gini.
