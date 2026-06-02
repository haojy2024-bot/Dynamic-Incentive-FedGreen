# Dynamic Incentive-FedGreen Experiments

This directory contains the experiment prototype for the paper mechanism
Dynamic Incentive-FedGreen. It extends the original FedGreen/FjORD training
loop with dynamic carbon intensity, client private cost, data value, green
payment, individual rationality filtering, budget filtering, and fairness
compensation.

## Example Runs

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

Each run writes a folder under `--results_root`:

- `global_rounds.csv`: round-level accuracy, carbon, payment, welfare, fairness.
- `client_rounds.csv`: client-level availability, selection, `d_i`, `g_i`, `c_i`, `p_i`, payment, utility, carbon.
- `summary.csv`: final accuracy, total carbon, carbon per accuracy, payment, welfare, participation Gini.

Analyze all runs and generate property-validation figures:

```bash
python analyze_incentive_results.py \
    --results_root experiment_results \
    --output_dir experiment_analysis
```

The analysis script produces Spearman correlations for the 4.6 properties and
figures for `g_i` vs `p_i`, `d_i` vs `p_i`, carbon curves, accuracy curves, and
participation Gini curves.
