# Dynamic Incentive-FedGreen Experiments

This directory contains the experiment prototype for the paper mechanism
Dynamic Incentive-FedGreen. It extends the original FedGreen/FjORD training
loop with dynamic carbon intensity, client private cost, data value, green
payment, individual rationality filtering, hard budget feasibility, a
cardinality-constrained knapsack FPTAS, and availability-aware participation
queues.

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
    --selection_rule fptas \
    --platform_value_max 100 \
    --saturation_xi 10 \
    --platform_carbon_weight 1.0 \
    --lyapunov_nu 1.0 \
    --fptas_epsilon 0.1 \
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
    --selection_rule fptas \
    --min_participation_rate 0.05 \
    --fptas_epsilon 0.1 \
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
- `Incentive-FedGreen`: payment-induced training response, individual
  rationality filtering, drift-adjusted green value, and K-item knapsack FPTAS.
- `Fair-Incentive-FedGreen`: additionally enables the payment fairness term and
  availability-aware minimum-participation queue.

## Dynamic Selection Pipeline

For the two incentive mechanisms, the default `--selection_rule fptas` executes
the paper-facing rule in this order:

1. Compute the full-load physical carbon coefficient for every available
   client and convert it to the common utility scale with
   `--carbon_utility_scale`.
2. Compute the conditional utility-maximizing training strength `p_i`, then
   derive contribution, physical carbon, payment, and client utility.
3. Compute the saturating-benefit marginal weight, linearized green net value,
   budget shadow cost, and participation-queue compensation.
4. Remove clients that violate individual rationality or the effective hard
   budget, then solve the remaining K-item knapsack problem by value scaling.
5. Train and aggregate the selected clients, update cumulative contribution,
   the budget queue, and availability-aware participation queues.

`--selection_rule rank` retains the previous normalized contribution/cost
ranking as a low-complexity baseline. `--selection_rule probability` retains
the randomized baseline. These rules do not inherit the FPTAS guarantee.

For backward compatibility, the CLI name `--incentive_gamma` is retained; it
implements the manuscript fairness-payment coefficient \(\phi\) in
\(\phi/\sqrt{1+h_i(t)}\).

Adaptive FPTAS precision is enabled by default. It chooses a per-round epsilon
no larger than `--fptas_epsilon` so the multiplicative loss is also bounded by
`--fptas_additive_tolerance`. Use `--fixed_fptas_epsilon` for a fixed-
complexity finite-horizon experiment.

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
- `metrics.csv` / `global_rounds.csv`: round-level accuracy, physical carbon,
  carbon cost, exact marginal model benefit, payment, platform utility, FPTAS
  objective, and virtual queues.
- `client_rounds.csv`: client-level availability, selection, `d_i`, `g_i`,
  `c_i`, `p_i`, payment, utility, physical carbon, linearized value, drift
  value, participation queue, and availability-conditioned selection rate.
- `summary.csv`: final accuracy, total carbon, carbon per accuracy, payment,
  welfare, participation Gini, minimum availability-conditioned selection rate,
  and final queue states.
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
