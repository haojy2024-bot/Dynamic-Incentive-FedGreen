#!/usr/bin/env bash
set -euo pipefail

# Schema 2.5 utility-safe participation-queue diagnostics; seed 1234, 80 rounds.

PROJECT_DIR="${PROJECT_DIR:-/root/autodl-tmp/Dynamic-Incentive-FedGreen/DIFG}"
RESULTS_ROOT="${RESULTS_ROOT:-experiment_results}"
LOG_DIR="${LOG_DIR:-server_logs}"
DATASETS="${DATASETS:-emnist}"
SEEDS="1234"

cd "$PROJECT_DIR"
mkdir -p "$LOG_DIR"

if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    echo "ERROR: $PROJECT_DIR is not a Git working tree." >&2
    exit 1
fi

GIT_COMMIT="$(git rev-parse HEAD)"
if [[ -n "$(git status --porcelain)" ]]; then
    echo "ERROR: Git working tree is not clean. Commit or stash changes before running." >&2
    git status --short >&2
    exit 1
fi

echo "Project: $PROJECT_DIR"
echo "Git commit: $GIT_COMMIT"
echo "Results root: $RESULTS_ROOT"
echo "Datasets: $DATASETS"
echo "Seeds: $SEEDS"

COMMON_ARGS=(
    --datasets "$DATASETS"
    --seeds "$SEEDS"
    --mechanisms "Fair-Incentive-FedGreen"
    --n_rounds 80
    --n_learners 1
    --bz 64
    --lr 0.05
    --lr_scheduler multi_step
    --lr_schedule_clock global_round
    --log_freq 1
    --utility_guard exact_prune
    --min_round_platform_utility 0
    --offload_client_models
    --device cuda
    --optimizer sgd
    --sampling_rate 0.1
    --incentive_alpha 1.0
    --incentive_beta 0.5
    --incentive_gamma 0.0
    --fixed_participation_cost 0.0
    --privacy_opportunity_cost 0.0
    --round_budget 100
    --total_budget 8000
    --carbon_mode periodic
    --cost_mode uniform
    --availability_mode uniform
    --platform_value_max 500
    --saturation_xi 100
    --platform_carbon_weight 1.0
    --lyapunov_nu 1.0
    --fptas_epsilon 0.1
    --fptas_additive_tolerance 10
    --carbon_utility_scale 0.005
    --max_clients 100
    --results_root "$RESULTS_ROOT"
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

run_experiment() {
    local experiment_name="$1"
    shift

    echo "Starting experiment: $experiment_name"
    python ./run_incentive_benchmark_suite.py \
        "${COMMON_ARGS[@]}" \
        "$@" \
        --experiment_name "$experiment_name" \
        "${EXTRA_ARGS[@]}" \
        2>&1 | tee "$LOG_DIR/${experiment_name}.log"
}

run_experiment \
    s8_diag_queue_off_schema25_seed1234_r80 \
    --selection_rule fptas \
    --min_selected_clients 0 \
    --min_model_coverage 0 \
    --min_participation_rate 0.0

run_experiment \
    s8_diag_queue_r005_schema25_seed1234_r80 \
    --selection_rule fptas \
    --min_selected_clients 0 \
    --min_model_coverage 0 \
    --min_participation_rate 0.05

run_experiment \
    s8_diag_queue_r010_schema25_seed1234_r80 \
    --selection_rule fptas \
    --min_selected_clients 0 \
    --min_model_coverage 0 \
    --min_participation_rate 0.10

echo "All schema 2.5 S8 mechanism diagnostic experiments completed."
