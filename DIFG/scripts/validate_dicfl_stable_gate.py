"""Fail-fast validation for the DICFL-Stable EMNIST preflight package."""

import argparse
import glob
import math
import os

import pandas as pd


def _fail(message):
    raise RuntimeError(f"DICFL-Stable preflight gate failed: {message}")


def validate(results_root, expected_rounds_min=20, expected_rounds_max=30):
    global_paths = glob.glob(os.path.join(results_root, "**", "global_rounds.csv"), recursive=True)
    client_paths = glob.glob(os.path.join(results_root, "**", "client_rounds.csv"), recursive=True)
    if len(global_paths) != 1 or len(client_paths) != 1:
        _fail(f"expected one run, found {len(global_paths)} global and {len(client_paths)} client tables")
    global_df = pd.read_csv(global_paths[0])
    client_df = pd.read_csv(client_paths[0])
    if not expected_rounds_min <= len(global_df) <= expected_rounds_max:
        _fail(f"round count {len(global_df)} is outside [{expected_rounds_min}, {expected_rounds_max}]")

    numeric_columns = [
        "accuracy", "loss", "total_carbon", "communication_carbon", "computation_carbon",
        "selected_clients", "max_selected_p", "effective_round_budget", "round_payment",
    ]
    for column in numeric_columns:
        if column not in global_df or not global_df[column].map(math.isfinite).all():
            _fail(f"{column} is missing or contains NaN/Inf")
    if (global_df["selected_clients"] < 5).any():
        _fail("a round selected fewer than five clients")
    if (global_df["max_selected_p"] < 0.6 - 1e-12).any():
        _fail("a round has max(p_i) below 0.6")
    if (global_df["stability_constraints_met"] != 1).any():
        _fail("stability_constraints_met is false")
    if (global_df["round_payment"] > global_df["effective_round_budget"] + 1e-8).any():
        _fail("round budget was exceeded")
    if (global_df["selected_clients"] > global_df["selection_capacity"]).any():
        _fail("selection capacity was exceeded")
    carbon_error = (
        global_df["total_carbon"]
        - global_df["communication_carbon"]
        - global_df["computation_carbon"]
    ).abs().max()
    if carbon_error > 1e-8:
        _fail(f"carbon decomposition error is {carbon_error}")

    selected = client_df[client_df["selected"] == 1]
    if (selected["available"] != 1).any():
        _fail("an offline client was selected")
    if (selected["ir_feasible"] != 1).any() or (selected["candidate_utility"] < -1e-8).any():
        _fail("individual rationality was violated")
    if (selected["budget_feasible"] != 1).any():
        _fail("an individually budget-infeasible client was selected")

    after_round_ten = global_df[global_df["round"] >= 10]["accuracy"]
    max_drop = (-after_round_ten.diff()).clip(lower=0).max()
    if pd.notna(max_drop) and max_drop > 0.10 + 1e-12:
        _fail(f"maximum post-round-10 accuracy drop is {max_drop:.6f}")
    print(
        f"DICFL-Stable preflight passed: {len(global_df)} rounds, "
        f"max post-round-10 drop={0.0 if pd.isna(max_drop) else max_drop:.6f}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_root", required=True)
    args = parser.parse_args()
    validate(os.path.abspath(args.results_root))


if __name__ == "__main__":
    main()
