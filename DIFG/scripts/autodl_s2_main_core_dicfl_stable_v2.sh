#!/usr/bin/env bash
set -euo pipefail
if [[ "${ALLOW_LEGACY_PROTOCOL:-0}" != "1" ]]; then
    echo "Historical protocol only. Use scripts/autodl_s2_main_core.sh for seed1234 / 80 rounds." >&2
    exit 2
fi

# Compatibility/diagnostic path only.  The paper-aligned DICFL main mechanism
# uses autodl_s2_main_core_dicfl_theory_aligned_v3.sh and selection_rule=fptas.
# This script is deliberately opt-in to prevent accidental use in paper tables.

if [[ "${ALLOW_LEGACY_STABLE_DIAGNOSTIC:-0}" != "1" ]]; then
    echo "ERROR: legacy Stable is diagnostic-only and is not the paper-aligned mechanism." >&2
    echo "Use autodl_s2_main_core_dicfl_theory_aligned_v3.sh, or set ALLOW_LEGACY_STABLE_DIAGNOSTIC=1 explicitly." >&2
    exit 2
fi

PROJECT_DIR="${PROJECT_DIR:-/root/autodl-tmp/Dynamic-Incentive-FedGreen/DIFG}"
cd "$PROJECT_DIR"

python -m pytest tests -q -p no:cacheprovider --basetemp "/tmp/dicfl_stable_pytest_$$"

PREFLIGHT_ROOT="${PREFLIGHT_ROOT:-experiment_results/preflight_dicfl_stable_$(date +%Y%m%d-%H%M%S)}"

python ./run_incentive_benchmark_suite.py \
    --datasets "emnist" \
    --seeds "777" \
    --mechanisms "Fair-Incentive-FedGreen" \
    --n_rounds 25 \
    --n_learners 1 \
    --bz 64 \
    --lr 0.05 \
    --lr_scheduler multi_step \
    --lr_schedule_clock global_round \
    --log_freq 1 \
    --device cuda \
    --optimizer sgd \
    --sampling_rate 0.1 \
    --incentive_alpha 1.0 \
    --incentive_beta 0.5 \
    --incentive_gamma 0.0 \
    --fixed_participation_cost 0.0 \
    --privacy_opportunity_cost 0.0 \
    --round_budget 100 \
    --total_budget 10000 \
    --carbon_mode periodic \
    --cost_mode uniform \
    --availability_mode uniform \
    --selection_rule fptas_stable \
    --min_selected_clients 5 \
    --min_model_coverage 0.6 \
    --platform_value_max 100 \
    --saturation_xi 10 \
    --platform_carbon_weight 1.0 \
    --lyapunov_nu 1.0 \
    --min_participation_rate 0.05 \
    --fptas_epsilon 0.1 \
    --fptas_additive_tolerance 10 \
    --carbon_utility_scale 0.01 \
    --max_clients 200 \
    --results_root "$PREFLIGHT_ROOT" \
    --experiment_name s2_diag_dicfl_stable_compat_schema24_preflight_seed777 \
    --skip_analysis \
    -- \
    --local_steps 1 \
    --p_min 0.2 \
    --p_max 1.0 \
    --payment_base 0 \
    --average_budget 100 \
    --model_size 8 \
    --upload_rate 41 \
    --download_rate 10

python ./scripts/validate_dicfl_stable_gate.py --results_root "$PREFLIGHT_ROOT"

python ./run_incentive_benchmark_suite.py \
    --datasets "emnist,cifar10" \
    --seeds "1234,2024,3407,45231,9876" \
    --mechanisms "Fair-Incentive-FedGreen" \
    --n_rounds 100 \
    --n_learners 1 \
    --bz 64 \
    --lr 0.05 \
    --lr_scheduler multi_step \
    --lr_schedule_clock global_round \
    --log_freq 1 \
    --device cuda \
    --optimizer sgd \
    --sampling_rate 0.1 \
    --incentive_alpha 1.0 \
    --incentive_beta 0.5 \
    --incentive_gamma 0.0 \
    --fixed_participation_cost 0.0 \
    --privacy_opportunity_cost 0.0 \
    --round_budget 100 \
    --total_budget 10000 \
    --carbon_mode periodic \
    --cost_mode uniform \
    --availability_mode uniform \
    --selection_rule fptas_stable \
    --min_selected_clients 5 \
    --min_model_coverage 0.6 \
    --platform_value_max 100 \
    --saturation_xi 10 \
    --platform_carbon_weight 1.0 \
    --lyapunov_nu 1.0 \
    --min_participation_rate 0.05 \
    --fptas_epsilon 0.1 \
    --fptas_additive_tolerance 10 \
    --carbon_utility_scale 0.01 \
    --max_clients 200 \
    --results_root experiment_results \
    --experiment_name s2_diag_dicfl_stable_compat_schema24 \
    --skip_analysis \
    -- \
    --local_steps 1 \
    --p_min 0.2 \
    --p_max 1.0 \
    --payment_base 0 \
    --average_budget 100 \
    --model_size 8 \
    --upload_rate 41 \
    --download_rate 10
