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
    --experiment_name full_4datasets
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

The benchmark entrypoint creates one timestamped experiment package under
`--results_root`, for example:

```text
experiment_results/
  20260610-153012_full_4datasets/
    manifest.json
    commands.txt
    index.csv
    emnist/
      seed1234/
        Incentive-FedGreen/
          metrics.csv
          global_rounds.csv
          client_rounds.csv
          summary.csv
          config.json
          metrics.json
          tensorboard/
    _analysis/
      summary_all_runs.csv
      global_rounds_all_runs.csv
      client_rounds_all_runs.csv
      analysis_sources.csv
      figure_data/
      figures/
```

Use `--experiment_name seed1234_4datasets` to make the package folder easy to
identify. Single-run artifacts are grouped by `dataset/seed/mechanism`. If the
same run is repeated inside the same package, a `_repeatNNN_YYYYMMDD-HHMMSS`
suffix is appended and older data is preserved.

- `manifest.json`: batch-level datasets, mechanisms, seeds, arguments, and output paths.
- `commands.txt`: exact `run_experiment.py` commands launched by the suite.
- `index.csv`: one row per completed run with paths to its artifacts.
- `metrics.csv` / `global_rounds.csv`: round-level accuracy, carbon, payment, welfare, fairness.
- `client_rounds.csv`: client-level availability, selection, `d_i`, `g_i`, `c_i`, `p_i`, payment, utility, carbon.
- `summary.csv`: final accuracy, total carbon, carbon per accuracy, payment, welfare, participation Gini.
- `config.json`: arguments and incentive configuration for the run.
- `metrics.json`: APDP-style reproducible data package for the run.
- `tensorboard/`: TensorBoard event logs for that run.

Analyze all runs and generate property-validation figures:

```bash
python analyze_incentive_results.py \
    --results_root experiment_results/20260610-153012_full_4datasets \
    --output_dir experiment_results/20260610-153012_full_4datasets/_analysis
```

Repeated analysis runs preserve older outputs under
`_analysis/repeatNNN_YYYYMMDD-HHMMSS/`.

The analysis script produces Spearman correlations for the 4.6 properties and
figures for `g_i` vs `p_i`, `d_i` vs `p_i`, carbon curves, accuracy curves, and
participation Gini curves. It also saves aggregate tables for all runs, beta
sensitivity, gamma fairness sensitivity, and per-client participation counts.
It also generates paper-facing comparison figures including accuracy-carbon
Pareto scatter plots and bar charts for final accuracy, total carbon, carbon per
accuracy, total payment, and participation Gini.

To locate one run, use:

```bash
cat experiment_results/20260610-153012_full_4datasets/index.csv
ls experiment_results/20260610-153012_full_4datasets/cifar10/seed1234/Incentive-FedGreen
```

To add FEMNIST later, run a new suite with the same `--results_root` but a clear
new `--experiment_name`, then analyze the new package or combine packages from
their saved CSVs.
