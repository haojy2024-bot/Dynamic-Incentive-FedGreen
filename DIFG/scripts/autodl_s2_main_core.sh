#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/root/autodl-tmp/Dynamic-Incentive-FedGreen/DIFG}"
cd "$PROJECT_DIR"

python -m pytest tests -q -p no:cacheprovider --basetemp "/tmp/dicfl_s2_main_pytest_$$"

PREFLIGHT_ROOT="${PREFLIGHT_ROOT:-experiment_results/preflight_s2_main_theory_aligned_$(date +%Y%m%d-%H%M%S)}"

COMMON_ARGS=(
    --n_learners 1
    --bz 64
    --lr 0.05
    --lr_scheduler multi_step
    --lr_schedule_clock global_round
    --log_freq 1
    --device cuda
    --offload_client_models
    --optimizer sgd
    --sampling_rate 0.1
    --incentive_alpha 1.0
    --incentive_beta 0.5
    --incentive_gamma 0.0
    --fixed_participation_cost 0.0
    --privacy_opportunity_cost 0.0
    --round_budget 100
    --total_budget 10000
    --carbon_mode periodic
    --cost_mode uniform
    --availability_mode uniform
    --selection_rule fptas
    --min_selected_clients 0
    --min_model_coverage 0
    --utility_guard exact_prune
    --min_round_platform_utility 0
    --platform_value_max 100
    --saturation_xi 10
    --platform_carbon_weight 1.0
    --lyapunov_nu 1.0
    --min_participation_rate 0.05
    --fptas_epsilon 0.1
    --fptas_additive_tolerance 10
    --carbon_utility_scale 0.01
    --max_clients 200
    --skip_analysis
)

EXTRA_ARGS=(
    --
    --local_steps 1
    --p_min 0.2
    --p_max 1.0
    --payment_base 0
    --average_budget 100
    --model_size 8
    --upload_rate 41
    --download_rate 10
)

# Validate the paper-aligned DICFL path before launching the 50 formal runs.
python ./run_incentive_benchmark_suite.py \
    --datasets "emnist" \
    --seeds "777" \
    --mechanisms "Fair-Incentive-FedGreen" \
    --n_rounds 25 \
    --results_root "$PREFLIGHT_ROOT" \
    --experiment_name s2_main_theory_aligned_preflight_seed777 \
    "${COMMON_ARGS[@]}" \
    "${EXTRA_ARGS[@]}"

python ./scripts/validate_dicfl_theory_aligned_gate.py --results_root "$PREFLIGHT_ROOT"

python ./run_incentive_benchmark_suite.py \
    --datasets "emnist,cifar10" \
    --seeds "1234,2024,3407,45231,9876" \
    --mechanisms "FedAvg-Random,Oort,FedGreen,CAFE,Fair-Incentive-FedGreen" \
    --n_rounds 100 \
    --oort_exploration_rate 0.2 \
    --oort_system_penalty 2.0 \
    --oort_preferred_duration -1 \
    --oort_pacer_step 0.1 \
    --oort_pacer_window 5 \
    --oort_duration_ema 0.5 \
    --cafe_utility_weight 1.0 \
    --cafe_carbon_budget_ratio 0.7 \
    --cafe_initial_queue 0.1 \
    --results_root experiment_results \
    --experiment_name s2_main_core_utility_safe_v4 \
    "${COMMON_ARGS[@]}" \
    "${EXTRA_ARGS[@]}"
