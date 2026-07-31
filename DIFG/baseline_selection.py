"""Selection utilities for matched external FL baselines.

The implementations in this module preserve the central decision signals of
Oort and CAFE while operating inside DICFL's common client-capacity and carbon
accounting environment. Result metadata labels both policies as adapted
implementations so they are not confused with the authors' original systems.
"""

import math

import numpy as np


def oort_statistical_utility(n_samples, mean_training_loss):
    """Approximate Oort's aggregate loss-based statistical utility."""
    return max(float(n_samples), 0.0) * abs(float(mean_training_loss))


def oort_client_score(
        statistical_utility,
        estimated_duration,
        preferred_duration,
        system_penalty,
        round_index,
        last_selected_round,
):
    """Combine statistical utility, temporal uncertainty, and straggler cost."""
    last_round = max(int(last_selected_round), 1)
    uncertainty = math.sqrt(
        0.1 * math.log(max(int(round_index) + 1, 2)) / last_round
    )
    score = max(float(statistical_utility), 0.0) + uncertainty
    duration = max(float(estimated_duration), 1e-12)
    preferred = max(float(preferred_duration), 1e-12)
    if duration > preferred:
        score *= (preferred / duration) ** max(float(system_penalty), 0.0)
    return float(score), float(uncertainty)


def select_oort_records(records, max_items, exploration_rate):
    """Select explored high-score clients and fast unexplored clients."""
    max_items = max(0, min(int(max_items), len(records)))
    if max_items == 0:
        return []

    explored = [record for record in records if record.get("oort_explored", False)]
    unexplored = [record for record in records if not record.get("oort_explored", False)]
    if not explored:
        return sorted(
            unexplored,
            key=lambda record: (record["estimated_duration"], record["client_id"]),
        )[:max_items]

    explore_count = 0
    if unexplored and exploration_rate > 0:
        explore_count = max(1, int(round(float(exploration_rate) * max_items)))
        explore_count = min(explore_count, max_items, len(unexplored))
    exploit_count = max_items - explore_count

    selected = sorted(
        explored,
        key=lambda record: (-record["selection_score"], record["client_id"]),
    )[:exploit_count]
    selected.extend(sorted(
        unexplored,
        key=lambda record: (record["estimated_duration"], record["client_id"]),
    )[:explore_count])

    if len(selected) < max_items:
        selected_ids = {record["client_id"] for record in selected}
        remaining = [record for record in records if record["client_id"] not in selected_ids]
        remaining.sort(
            key=lambda record: (-record.get("selection_score", 0.0), record["client_id"])
        )
        selected.extend(remaining[:max_items - len(selected)])
    return selected


def _signature(record):
    signature = np.asarray(record.get("data_signature", []), dtype=float).reshape(-1)
    if signature.size == 0:
        signature = np.asarray([max(float(record.get("data_value", 0.0)), 0.0)])
    norm = np.linalg.norm(signature)
    if norm <= 1e-12:
        return np.zeros_like(signature)
    return signature / norm


def facility_location_utility(selected_records, candidate_records):
    """Return a client-signature proxy for CAFE's coreset utility."""
    if not selected_records or not candidate_records:
        return 0.0
    selected_signatures = [_signature(record) for record in selected_records]
    total = 0.0
    for candidate in candidate_records:
        candidate_signature = _signature(candidate)
        total += max(
            float(np.dot(candidate_signature, selected_signature))
            for selected_signature in selected_signatures
        )
    return float(total)


def cafe_objective(selected_records, candidate_records, utility_weight, carbon_queue):
    utility = facility_location_utility(selected_records, candidate_records)
    carbon_cost = sum(float(record.get("carbon_cost", 0.0)) for record in selected_records)
    return float(utility_weight) * utility - float(carbon_queue) * carbon_cost


def select_cafe_records(records, max_items, utility_weight, carbon_queue):
    """Capacity-aware greedy adaptation of CAFE's per-slot objective."""
    max_items = max(0, min(int(max_items), len(records)))
    selected = []
    remaining = list(records)
    current_objective = 0.0
    while remaining and len(selected) < max_items:
        best_record = None
        best_marginal = float("-inf")
        for record in remaining:
            objective = cafe_objective(
                selected + [record], records, utility_weight, carbon_queue
            )
            marginal = objective - current_objective
            record["cafe_marginal_value"] = float(marginal)
            if (
                    marginal > best_marginal
                    or (
                        math.isclose(marginal, best_marginal)
                        and best_record is not None
                        and record["client_id"] < best_record["client_id"]
                    )
            ):
                best_record = record
                best_marginal = marginal
        if best_record is None or best_marginal <= 0.0:
            break
        selected.append(best_record)
        remaining.remove(best_record)
        current_objective += best_marginal
    return selected, {
        "objective": float(current_objective),
        "facility_utility": facility_location_utility(selected, records),
        "carbon_cost": sum(float(record.get("carbon_cost", 0.0)) for record in selected),
    }


def update_cafe_carbon_queue(queue, round_carbon_cost, average_carbon_cost):
    return max(
        0.0,
        float(queue) + float(round_carbon_cost) - float(average_carbon_cost),
    )
