import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest

from aggregator import FjordAggregator
from incentive import (
    IncentiveConfig,
    adaptive_fptas_epsilon,
    cardinality_knapsack_fptas,
    drift_plus_penalty_value,
    exact_round_model_benefit,
    marginal_benefit_weight,
    update_budget_queue,
    update_participation_queue,
    dynamic_training_strength,
)


class _FakeClient:
    def __init__(self, client_id, data_value, carbon_intensity, private_cost):
        self.clientID = client_id
        self.current_available = True
        self.data_value = data_value
        self.carbonIntensity = carbon_intensity
        self.private_cost = private_cost
        self.selected_count = 0
        self.energyClient = 65.0
        self.upload_rate = 41.0
        self.download_rate = 10.0
        self.current_carbon_coefficient = carbon_intensity
        self.carbon_group = "test"

    def selectgreen_p(self):
        return dynamic_training_strength(
            self.data_value,
            self.current_carbon_coefficient,
            self.private_cost,
            alpha=2.0,
            beta=0.1,
            p_min=0.2,
            p_max=1.0,
        )


def _exact_knapsack_value(records, budget, max_items):
    best = 0.0
    for size in range(max_items + 1):
        for subset in itertools.combinations(records, size):
            if sum(record["payment"] for record in subset) <= budget:
                best = max(best, sum(record["drift_value_positive"] for record in subset))
    return best


def test_cardinality_knapsack_fptas_respects_constraints_and_bound():
    records = [
        {"client_id": 0, "payment": 4.0, "drift_value_positive": 9.0},
        {"client_id": 1, "payment": 3.0, "drift_value_positive": 7.0},
        {"client_id": 2, "payment": 2.0, "drift_value_positive": 4.5},
        {"client_id": 3, "payment": 1.0, "drift_value_positive": 2.0},
    ]
    epsilon = 0.1
    selected, diagnostics = cardinality_knapsack_fptas(
        records,
        budget=6.0,
        max_items=2,
        epsilon=epsilon,
    )

    objective = sum(record["drift_value_positive"] for record in selected)
    optimum = _exact_knapsack_value(records, budget=6.0, max_items=2)
    assert len(selected) <= 2
    assert sum(record["payment"] for record in selected) <= 6.0
    assert objective >= (1.0 - epsilon) * optimum
    assert diagnostics["objective"] == pytest.approx(objective)


def test_zero_cost_positive_value_is_supported_by_dynamic_programming():
    records = [
        {"client_id": 0, "payment": 0.0, "drift_value_positive": 3.0},
        {"client_id": 1, "payment": 2.0, "drift_value_positive": 4.0},
    ]
    selected, _ = cardinality_knapsack_fptas(records, budget=2.0, max_items=2, epsilon=0.1)
    assert {record["client_id"] for record in selected} == {0, 1}


def test_adaptive_epsilon_imposes_uniform_additive_error_target():
    epsilon = adaptive_fptas_epsilon(
        max_epsilon=0.1,
        additive_tolerance=2.0,
        max_items=5,
        max_value=20.0,
    )
    assert epsilon <= 0.1
    assert epsilon * 5 * 20.0 <= 2.0 + 1e-12


def test_virtual_queues_follow_budget_and_availability_aware_updates():
    assert update_budget_queue(2.0, round_payment=5.0, average_budget=4.0) == 3.0
    assert update_participation_queue(1.0, min_rate=0.2, available=False, selected=False) == 1.0
    assert update_participation_queue(1.0, min_rate=0.2, available=True, selected=False) == 1.2
    assert update_participation_queue(1.0, min_rate=0.2, available=True, selected=True) == pytest.approx(0.2)


def test_budget_queue_reduces_high_payment_drift_value():
    low_pressure = drift_plus_penalty_value(5.0, payment=2.0, budget_queue=0.0, participation_queue=0.0, lyapunov_nu=1.0)
    high_pressure = drift_plus_penalty_value(5.0, payment=2.0, budget_queue=3.0, participation_queue=0.0, lyapunov_nu=1.0)
    assert high_pressure < low_pressure


def test_saturating_benefit_has_declining_marginal_weight():
    early = marginal_benefit_weight(0.0, value_max=100.0, saturation_xi=10.0)
    late = marginal_benefit_weight(20.0, value_max=100.0, saturation_xi=10.0)
    gain = exact_round_model_benefit(20.0, 2.0, value_max=100.0, saturation_xi=10.0)
    assert early > late > 0.0
    assert gain > 0.0


def test_incentive_parameters_enforce_beta_below_platform_carbon_weight():
    with pytest.raises(ValueError):
        IncentiveConfig(
            mechanism="Incentive-FedGreen",
            beta=1.0,
            platform_carbon_weight=1.0,
        )


def test_fjord_aggregator_candidate_to_fptas_selection_path():
    config = IncentiveConfig(
        mechanism="Fair-Incentive-FedGreen",
        alpha=2.0,
        beta=0.1,
        gamma=0.5,
        payment_base=1.0,
        selection_rule="fptas",
        round_budget=10.0,
        total_budget=100.0,
        total_rounds=10,
        min_participation_rate=0.2,
        carbon_utility_scale=0.001,
    )
    aggregator = FjordAggregator.__new__(FjordAggregator)
    aggregator.incentive_config = config
    aggregator.clients = [
        _FakeClient(0, 1.0, 0.15, 0.2),
        _FakeClient(1, 0.8, 0.47, 0.4),
        _FakeClient(2, 0.6, 0.895, 0.6),
    ]
    aggregator.cumulative_contribution = 0.0
    aggregator.budget_queue = 0.0
    aggregator.participation_queues = {0: 0.0, 1: 0.5, 2: 1.0}
    aggregator.n_clients_per_round = 2
    aggregator.total_payment = 0.0
    aggregator.round_selection_diagnostics = {}
    aggregator.round_omega = 0.0

    records = aggregator._candidate_records()
    selected = aggregator._select_candidate_records(records)

    assert len(records) == 3
    assert len(selected) <= 2
    assert sum(record["payment"] for record in selected) <= config.round_budget
    assert all(record["utility"] >= 0 for record in selected)
    assert all(record["carbon_cost"] == pytest.approx(record["carbon"] * config.carbon_utility_scale) for record in records)
    assert all("linearized_value" in record and "drift_value" in record for record in records)
    assert aggregator.round_selection_diagnostics["epsilon"] <= config.fptas_epsilon
    assert aggregator.round_selection_diagnostics["available_count"] == len(records)
    assert "feasible_count" in aggregator.round_selection_diagnostics
    assert "kappa" in aggregator.round_selection_diagnostics

    selected_ids = {record["client_id"] for record in selected}
    for client in aggregator.clients:
        client.selected_count = int(client.clientID in selected_ids)
    aggregator.round_participation_queues_before = {0: 0.0, 1: 0.5, 2: 1.0}
    aggregator.participation_queues = {0: 0.1, 1: 0.6, 2: 1.1}
    aggregator.availability_counts = {0: 1, 1: 1, 2: 1}
    aggregator.c_round = 1
    rows = aggregator._build_round_client_records(records, selected)
    unselected_row = next(row for row in rows if not row["selected"])
    assert unselected_row["candidate_payment"] is not None
    assert unselected_row["candidate_carbon_cost"] is not None
    assert unselected_row["payment"] == 0.0
    assert unselected_row["participation_queue_before"] != unselected_row["participation_queue_after"]
