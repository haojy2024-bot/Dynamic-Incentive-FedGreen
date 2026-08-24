"""Fail-fast gate for the paper-aligned DICFL preflight package."""

import argparse
import glob
import math
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from experiment_artifacts import SCHEMA_VERSION


def _fail(message):
    raise RuntimeError(f"paper-aligned DICFL preflight gate failed: {message}")


def validate(results_root, expected_rounds_min=20, expected_rounds_max=30):
    global_paths = glob.glob(os.path.join(results_root, "**", "global_rounds.csv"), recursive=True)
    client_paths = glob.glob(os.path.join(results_root, "**", "client_rounds.csv"), recursive=True)
    if len(global_paths) != 1 or len(client_paths) != 1:
        _fail(f"expected one run, found {len(global_paths)} global and {len(client_paths)} client tables")

    global_df = pd.read_csv(global_paths[0])
    client_df = pd.read_csv(client_paths[0])
    if not expected_rounds_min <= len(global_df) <= expected_rounds_max:
        _fail(f"round count {len(global_df)} is outside [{expected_rounds_min}, {expected_rounds_max}]")
    if set(global_df["schema_version"].astype(str)) != {SCHEMA_VERSION}:
        _fail(f"schema_version is not {SCHEMA_VERSION}")
    if set(global_df["selection_rule"].astype(str)) != {"fptas"}:
        _fail("selection_rule is not the paper-aligned fptas rule")
    if set(global_df["utility_guard"].astype(str)) != {"exact_prune"}:
        _fail("utility_guard is not exact_prune")

    numeric_columns = [
        "accuracy", "loss", "total_carbon", "communication_carbon", "computation_carbon",
        "selected_clients", "effective_round_budget", "round_payment",
    ]
    for column in numeric_columns:
        if column not in global_df or not global_df[column].map(math.isfinite).all():
            _fail(f"{column} is missing or contains NaN/Inf")
    if (global_df["stability_fill_clients"] != 0).any():
        _fail("a Stable post-hoc fill entered the paper-aligned run")
    if (global_df["round_payment"] > global_df["effective_round_budget"] + 1e-8).any():
        _fail("round budget was exceeded")
    if (global_df["selected_clients"] > global_df["selection_capacity"]).any():
        _fail("selection capacity was exceeded")
    if (global_df["platform_utility"] < -1e-8).any():
        _fail("the utility-safe path realized negative platform utility")
    prediction_error = (
        global_df["platform_utility"] - global_df["predicted_exact_utility"]
    ).abs().max()
    if prediction_error > 1e-8:
        _fail(f"predicted/realized exact utility mismatch is {prediction_error}")
    empty = global_df[global_df["selected_clients"] == 0]
    zero_fields = [
        "total_carbon", "round_payment", "round_contribution", "model_benefit",
        "platform_utility",
    ]
    if not empty.empty and (empty[zero_fields].abs() > 1e-8).any().any():
        _fail("an empty utility-safe round incurred training contribution, carbon, payment, or utility")
    if not empty.empty and empty["utility_guard_skip_reason"].fillna("").eq("").any():
        _fail("an empty round lacks an auditable utility-guard skip reason")

    carbon_error = (
        global_df["total_carbon"]
        - global_df["communication_carbon"]
        - global_df["computation_carbon"]
    ).abs().max()
    if carbon_error > 1e-8:
        _fail(f"carbon decomposition error is {carbon_error}")

    available = client_df[client_df["available"] == 1]
    if (available["fairness_bonus"].fillna(0.0).abs() > 1e-12).any():
        _fail("fairness compensation leaked into the payment path")
    selected = client_df[client_df["selected"] == 1]
    if (selected["eligible"] != 1).any():
        _fail("a client was selected outside the eligibility-conditioned fairness domain")
    if (selected["ir_feasible"] != 1).any() or (selected["candidate_utility"] < -1e-8).any():
        _fail("individual rationality was violated")
    if (selected["budget_feasible"] != 1).any() or (selected["candidate_payment"] < -1e-8).any():
        _fail("payment feasibility was violated")
    if (selected["utility_safe_eligible"] != 1).any() or (selected["utility_safe_value"] <= 0).any():
        _fail("a selected client bypassed utility-safe admission")

    after_round_ten = global_df[global_df["round"] >= 10]["accuracy"]
    max_drop = (-after_round_ten.diff()).clip(lower=0).max()
    if pd.notna(max_drop) and max_drop > 0.10 + 1e-12:
        _fail(f"maximum post-round-10 accuracy drop is {max_drop:.6f}")
    print(
        f"utility-safe DICFL preflight passed: {len(global_df)} rounds, "
        f"empty utility-safe rounds={len(empty)}, "
        f"max post-round-10 drop={0.0 if pd.isna(max_drop) else max_drop:.6f}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_root", required=True)
    args = parser.parse_args()
    validate(os.path.abspath(args.results_root))


if __name__ == "__main__":
    main()
