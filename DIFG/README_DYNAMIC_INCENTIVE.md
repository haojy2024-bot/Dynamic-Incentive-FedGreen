# Dynamic Incentive-FedGreen Experiments

This directory contains the experiment prototype for the paper mechanism
Dynamic Incentive-FedGreen. It extends the original FedGreen/FjORD training
loop with dynamic carbon intensity, client private cost, data value, green
payment, individual rationality filtering, hard budget feasibility, a
cardinality-constrained knapsack FPTAS, and availability-aware participation
queues.

The paper-aligned formal experiment protocol, acceptance rules, ablations,
sensitivity studies, and theory-to-evidence matrix are documented in
[EXPERIMENTS.md](EXPERIMENTS.md).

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
- `Fair-Incentive-FedGreen`: additionally enables the eligibility-conditioned
  participation-deficit queue. Fairness does not enter the payment formula.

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
   budget. With `--utility_guard exact_prune`, admit only clients with positive
   conservative platform net value, then solve the K-item linearized knapsack.
5. Check the exact set utility before training. If necessary, prune the set or
   skip the round. Empty rounds add zero contribution, carbon, payment and utility.
6. Train and aggregate the selected clients, update cumulative contribution,
   the budget queue, and utility-safe eligibility-conditioned participation queues.

`--selection_rule rank` retains the previous normalized contribution/cost
ranking as a low-complexity baseline. `--selection_rule probability` retains
the randomized baseline. These rules do not inherit the FPTAS guarantee.

For backward compatibility, `--incentive_gamma` is retained but has no effect on
the payment. The main experiment fixes alpha/beta ex ante; it does not optimize
leader prices or solve a full dynamic Stackelberg equilibrium. Training strengths
are conditional best responses for invited clients with estimable parameters.

Platform model benefit is the increment `B(C + q) - B(C)`, where `C` is prior
cumulative contribution, `q = sum(d_i * p_i)` and `B(C) = Vmax*C/(C+xi)`.
It is a contribution-based proxy, not measured accuracy improvement. `xi` is a
saturation scale. FPTAS guarantees apply only to the fixed-round linearized
candidate-set objective, not to multi-round global platform utility.

The analysis script rejects incomplete/hash-mismatched canonical client logs by
default. Explicit `--payment_source round` reconstructs the additive raw transfer
from verified global contribution and carbon totals, and skips client audits.
This is ex-post settlement of native trajectories, not proof that baselines
satisfy the same individual-rationality or response constraints.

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
          run_20260731T120000000000Z_a1b2c3d4e5f6/
            run_config.json
            run_command.txt
            environment.json
            run_status.json
            data_artifacts/
              dataset_manifest.json
              client_partition_manifest.csv
            global_rounds.csv
            client_rounds.csv
            summary.csv
            metrics.json
            artifact_manifest.csv
            tensorboard/
    _analysis/
      completeness_report.csv
      summary_all_runs.csv
      global_rounds_all_runs.csv
      client_rounds_all_runs.csv
      analysis_sources.csv
      figure_data/
      figures/
```

Use `--experiment_name seed1234_4datasets` to make the package folder easy to
identify. Single-run artifacts are grouped by `dataset/seed/mechanism/run_id`.
The run ID contains a UTC launch timestamp and a scientific-configuration hash,
so repeated runs remain unique while equivalent configurations remain identifiable.
Older data is never overwritten.

- `manifest.json`: the expected batch matrix and the live status of every task.
- `commands.txt`: exact `run_experiment.py` commands launched by the suite.
- `index.csv`: one row per completed run with a unique run ID and canonical artifact paths.
- `run_config.json`, `run_command.txt`, and `environment.json`: arguments, source
  revision, exact command, dependency versions, CUDA state, and device information.
- `run_status.json`: `running`, `completed`, or `failed` lifecycle state and the
  last durably saved round.
- `data_artifacts/`: client partition summaries, label fingerprints, dynamic-profile
  seeds, and a package-level partition fingerprint.
- `global_rounds.csv`: the canonical round-level table containing accuracy, physical carbon,
  carbon cost, exact marginal model benefit, payment, platform utility, FPTAS
  objective, solver diagnostics, cumulative state, and virtual queues before and
  after each update.
- `client_rounds.csv`: client-level availability, selection, `d_i`, `g_i`,
  `c_i`, `p_i`, candidate and realized payment/utility/carbon, feasibility flags,
  rejection reason, linearized value, drift value, queue states, and
  availability-conditioned selection rate.
- `summary.csv`: final accuracy, total carbon, carbon per accuracy, payment,
  welfare, participation Gini, minimum availability-conditioned selection rate,
  and final queue states.
- `metrics.json`: a lightweight compatibility index pointing to the canonical CSV files.
- `artifact_manifest.csv`: artifact roles, byte sizes, and SHA-256 integrity hashes.
- `tensorboard/`: TensorBoard event logs for that run.

Analyze all runs and generate property-validation figures:

```bash
python analyze_incentive_results.py \
    --results_root experiment_results/20260610-153012_full_4datasets \
    --output_dir experiment_results/20260610-153012_full_4datasets/_analysis \
    --require_complete
```

Formal batch analysis reads only runs declared by `manifest.json` and `index.csv`.
With `--require_complete`, missing, failed, duplicated, or schema-incompatible runs
stop analysis after a `completeness_report.csv` is written. Repeated analysis runs preserve older outputs under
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
