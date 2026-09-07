#!/usr/bin/env bash
set -euo pipefail
# DICFL-only subset of the current 80-round protocol; no automatic preflight.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export MECHANISMS="Fair-Incentive-FedGreen"
export EXPERIMENT_NAME="s2_main_core_dicfl_utility_safe_v4_seed1234_r80"
exec bash "$SCRIPT_DIR/autodl_s2_main_core.sh"
