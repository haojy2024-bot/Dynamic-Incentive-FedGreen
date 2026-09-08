import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
import torch

from aggregator import FjordAggregator
from incentive import (
    IncentiveConfig,
    adaptive_fptas_epsilon,
    cardinality_knapsack_fptas,
    drift_plus_penalty_value,
    exact_round_model_benefit,
    exact_round_platform_utility,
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


def test_virtual_queues_follow_budget_and_eligibility_aware_updates():
    assert update_budget_queue(2.0, round_payment=5.0, average_budget=4.0) == 3.0
    assert update_participation_queue(1.0, min_rate=0.2, eligible=False, selected=False) == 1.0
    assert update_participation_queue(1.0, min_rate=0.2, eligible=True, selected=False) == 1.2
    assert update_participation_queue(1.0, min_rate=0.2, eligible=True, selected=True) == pytest.approx(0.2)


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


def test_exact_round_platform_utility_includes_carbon_and_payment():
    utility = exact_round_platform_utility(
        cumulative_contribution=20.0,
        round_contribution=2.0,
        round_carbon_cost=1.5,
        round_payment=2.0,
        value_max=100.0,
        saturation_xi=10.0,
        carbon_weight=0.5,
    )
    benefit = exact_round_model_benefit(20.0, 2.0, 100.0, 10.0)
    assert utility == pytest.approx(benefit - 0.75 - 2.0)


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
    assert all(record["fairness_bonus"] == 0.0 for record in records)
    assert all(record["carbon_cost"] == pytest.approx(record["carbon"] * config.carbon_utility_scale) for record in records)
    assert all("linearized_value" in record and "drift_value" in record for record in records)
    assert aggregator.round_selection_diagnostics["epsilon"] <= config.fptas_epsilon
    assert aggregator.round_selection_diagnostics["available_count"] == len(records)
    assert aggregator.round_selection_diagnostics["eligible_count"] == len(records)
    assert "feasible_count" in aggregator.round_selection_diagnostics
    assert "kappa" in aggregator.round_selection_diagnostics

    selected_ids = {record["client_id"] for record in selected}
    for client in aggregator.clients:
        client.selected_count = int(client.clientID in selected_ids)
    aggregator.round_participation_queues_before = {0: 0.0, 1: 0.5, 2: 1.0}
    aggregator.participation_queues = {0: 0.1, 1: 0.6, 2: 1.1}
    aggregator.availability_counts = {0: 1, 1: 1, 2: 1}
    aggregator.eligibility_counts = {0: 1, 1: 1, 2: 1}
    aggregator.c_round = 1
    rows = aggregator._build_round_client_records(records, selected)
    unselected_row = next(row for row in rows if not row["selected"])
    assert unselected_row["candidate_payment"] is not None
    assert unselected_row["candidate_carbon_cost"] is not None
    assert unselected_row["payment"] == 0.0
    assert unselected_row["participation_queue_before"] != unselected_row["participation_queue_after"]
    assert unselected_row["eligible"] == 1
    from utility_accounting import validate_paper_alignment
    import pandas as pd
    paper_config = {"incentive_config": vars(config), "paper_alignment": {
        "version": "original_symbols_20260907", "symbols": config.paper_symbol_parameters(),
        "carbon_basis": "unscaled_C_i", "contribution_basis": "Q_FL_cumulative"}}
    assert validate_paper_alignment(paper_config, pd.DataFrame(rows))
    from run_experiment import _result_fieldnames
    assert {"theta_i", "a_i", "F_i", "H_i"}.issubset(_result_fieldnames()[1])


def test_negative_raw_transfer_is_rejected_before_fptas():
    aggregator = FjordAggregator.__new__(FjordAggregator)
    aggregator.incentive_config = IncentiveConfig(
        mechanism="Fair-Incentive-FedGreen",
        selection_rule="fptas",
        round_budget=10.0,
        total_budget=100.0,
        total_rounds=10,
    )
    aggregator.n_clients_per_round = 1
    aggregator.total_payment = 0.0
    aggregator.round_selection_diagnostics = {}
    records = [{
        "client_id": 0,
        "payment": -0.1,
        "utility": 0.2,
        "drift_value": 2.0,
        "drift_value_positive": 2.0,
    }]

    selected = aggregator._select_candidate_records(records)

    assert selected == []
    assert records[0]["budget_feasible"] == 0
    assert records[0]["solver_feasible"] == 0


def test_plain_fptas_never_applies_stable_fill_constraints():
    aggregator = FjordAggregator.__new__(FjordAggregator)
    aggregator.incentive_config = IncentiveConfig(
        mechanism="Fair-Incentive-FedGreen",
        selection_rule="fptas",
        round_budget=10.0,
        total_budget=100.0,
        total_rounds=10,
    )
    aggregator.n_clients_per_round = 5
    aggregator.total_payment = 0.0
    aggregator.round_selection_diagnostics = {}
    records = [
        _stable_record(0, 0.2, 1.0, 5.0),
        _stable_record(1, 0.8, 1.0, -1.0),
        _stable_record(2, 0.8, 1.0, -2.0),
    ]

    selected = aggregator._select_candidate_records(records)

    assert [record["client_id"] for record in selected] == [0]
    assert aggregator.round_selection_diagnostics["stability_fill_count"] == 0


def _stable_record(client_id, p_i, payment, drift):
    return {
        "client_id": client_id,
        "p_i": p_i,
        "payment": payment,
        "utility": 0.1,
        "drift_value": drift,
        "drift_value_positive": max(drift, 0.0),
    }


def _utility_record(client_id, contribution, carbon_cost, payment, drift):
    return {
        "client_id": client_id,
        "p_i": 1.0,
        "payment": payment,
        "utility": 0.1,
        "contribution": contribution,
        "carbon_cost": carbon_cost,
        "drift_value": drift,
        "drift_value_positive": max(drift, 0.0),
    }


def _utility_safe_aggregator(selection_rule="fptas", guard="exact_prune"):
    aggregator = FjordAggregator.__new__(FjordAggregator)
    aggregator.incentive_config = IncentiveConfig(
        mechanism="Fair-Incentive-FedGreen",
        selection_rule=selection_rule,
        utility_guard=guard,
        min_selected_clients=2 if selection_rule == "fptas_stable" else 0,
        min_model_coverage=0.0,
        round_budget=20.0,
        total_budget=100.0,
        total_rounds=10,
        platform_value_max=100.0,
        saturation_xi=10.0,
        platform_carbon_weight=1.0,
    )
    aggregator.n_clients_per_round = 2
    aggregator.total_payment = 0.0
    aggregator.cumulative_contribution = 20.0
    aggregator.round_selection_diagnostics = {}
    return aggregator


def test_utility_safe_gate_rejects_negative_platform_value_despite_large_drift():
    aggregator = _utility_safe_aggregator()
    records = [
        _utility_record(0, contribution=1.0, carbon_cost=0.0, payment=0.1, drift=1.0),
        _utility_record(1, contribution=0.1, carbon_cost=0.0, payment=2.0, drift=100.0),
    ]

    selected = aggregator._select_candidate_records(records)

    assert [record["client_id"] for record in selected] == [0]
    assert records[1]["utility_safe_eligible"] == 0
    assert aggregator.round_selection_diagnostics["utility_guard_rejected_candidates"] == 1
    assert aggregator._exact_selected_platform_utility(selected) > 0.0
    assert aggregator._exact_selected_platform_utility(selected) >= sum(
        record["utility_safe_value"] for record in selected
    )


def test_exact_utility_guard_prunes_worst_marginal_client():
    aggregator = _utility_safe_aggregator()
    selected = [
        _utility_record(0, contribution=1.0, carbon_cost=0.0, payment=0.1, drift=1.0),
        _utility_record(1, contribution=0.0, carbon_cost=0.0, payment=2.0, drift=100.0),
    ]
    diagnostics = {}

    guarded = aggregator._apply_utility_guard(selected, diagnostics)

    assert [record["client_id"] for record in guarded] == [0]
    assert selected[1]["removed_by_utility_guard"] == 1
    assert diagnostics["utility_guard_postcheck_activated"] == 1
    assert diagnostics["predicted_exact_utility"] > 0.0


def test_exact_utility_guard_returns_empty_set_when_no_nonempty_set_is_profitable():
    aggregator = _utility_safe_aggregator()
    selected = [
        _utility_record(0, contribution=0.0, carbon_cost=1.0, payment=1.0, drift=10.0),
        _utility_record(1, contribution=0.0, carbon_cost=1.0, payment=1.0, drift=9.0),
    ]
    diagnostics = {}

    guarded = aggregator._apply_utility_guard(selected, diagnostics)

    assert guarded == []
    assert diagnostics["predicted_exact_utility"] == pytest.approx(0.0)
    assert diagnostics["utility_guard_skip_reason"] == "non_positive_exact_platform_utility"


def test_stable_fill_cannot_bypass_utility_safe_admission():
    aggregator = _utility_safe_aggregator(selection_rule="fptas_stable")
    records = [
        _utility_record(0, contribution=1.0, carbon_cost=0.0, payment=0.1, drift=1.0),
        _utility_record(1, contribution=0.1, carbon_cost=0.0, payment=2.0, drift=100.0),
    ]

    selected = aggregator._select_candidate_records(records)

    assert [record["client_id"] for record in selected] == [0]
    assert records[1]["selected_by_stability_fill"] == 0
    assert "selected_count=" in aggregator.round_selection_diagnostics["stability_shortfall"]


def test_utility_safe_gate_can_resume_when_current_cost_falls():
    aggregator = _utility_safe_aggregator()
    high_cost = [_utility_record(0, contribution=1.0, carbon_cost=2.0, payment=0.1, drift=5.0)]
    low_cost = [_utility_record(0, contribution=1.0, carbon_cost=0.1, payment=0.1, drift=5.0)]

    assert aggregator._select_candidate_records(high_cost) == []
    resumed = aggregator._select_candidate_records(low_cost)

    assert [record["client_id"] for record in resumed] == [0]
    assert aggregator._exact_selected_platform_utility(resumed) > 0.0


def _stable_aggregator(round_budget=10.0):
    aggregator = FjordAggregator.__new__(FjordAggregator)
    aggregator.incentive_config = IncentiveConfig(
        mechanism="Fair-Incentive-FedGreen",
        selection_rule="fptas_stable",
        min_selected_clients=5,
        min_model_coverage=0.6,
        round_budget=round_budget,
        total_budget=100.0,
        total_rounds=10,
    )
    aggregator.n_clients_per_round = 5
    aggregator.total_payment = 0.0
    aggregator.round_selection_diagnostics = {}
    return aggregator


def test_stable_fptas_adds_coverage_anchor_and_minimum_clients():
    aggregator = _stable_aggregator()
    records = [
        _stable_record(0, 0.2, 1.0, 8.0),
        _stable_record(1, 0.3, 1.0, 7.0),
        _stable_record(2, 0.4, 1.0, -1.0),
        _stable_record(3, 0.5, 1.0, -2.0),
        _stable_record(4, 0.6, 1.0, -3.0),
        _stable_record(5, 0.8, 1.0, -4.0),
    ]

    selected = aggregator._select_candidate_records(records)

    assert len(selected) == 5
    assert max(record["p_i"] for record in selected) >= 0.6
    assert sum(record["payment"] for record in selected) <= 10.0
    assert sum(record["coverage_anchor"] for record in selected) == 1
    assert aggregator.round_selection_diagnostics["stability_shortfall"] == ""


def test_stable_fptas_records_budget_shortfall_without_violation():
    aggregator = _stable_aggregator(round_budget=3.0)
    records = [
        _stable_record(client_id, 0.6 if client_id == 0 else 0.2, 1.0, 5.0 - client_id)
        for client_id in range(6)
    ]

    selected = aggregator._select_candidate_records(records)

    assert len(selected) <= 3
    assert sum(record["payment"] for record in selected) <= 3.0
    assert "selected_count=" in aggregator.round_selection_diagnostics["stability_shortfall"]


def test_stable_fptas_records_empty_candidate_shortfall():
    aggregator = _stable_aggregator()

    selected = aggregator._select_candidate_records([])

    assert selected == []
    assert "candidate_unavailable" in aggregator.round_selection_diagnostics["stability_shortfall"]
    assert "coverage_candidate_unavailable" in aggregator.round_selection_diagnostics["stability_shortfall"]


def test_global_round_learning_rate_boundaries():
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([parameter], lr=0.05)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[50, 75], gamma=0.1)
    learner = type("LearnerStub", (), {"optimizer": optimizer, "lr_scheduler": scheduler})()
    aggregator = FjordAggregator.__new__(FjordAggregator)
    aggregator.incentive_config = IncentiveConfig(lr_schedule_clock="global_round")
    aggregator.global_learners_ensemble = [learner]
    aggregator.initial_learning_rate = 0.05

    assert aggregator._learning_rate_for_round(50) == pytest.approx(0.05)
    assert aggregator._learning_rate_for_round(51) == pytest.approx(0.005)
    assert aggregator._learning_rate_for_round(75) == pytest.approx(0.005)
    assert aggregator._learning_rate_for_round(76) == pytest.approx(0.0005)


def test_global_round_sets_identical_learning_rate_for_selected_clients():
    aggregator = _stable_aggregator()
    aggregator.incentive_config.lr_schedule_clock = "global_round"
    aggregator.c_round = 50
    aggregator.initial_learning_rate = 0.05
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([parameter], lr=0.05)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[50, 75], gamma=0.1)
    aggregator.global_learners_ensemble = [
        type("GlobalLearner", (), {"optimizer": optimizer, "lr_scheduler": scheduler})()
    ]

    class LocalLearner:
        def __init__(self):
            self.value = None

        def set_learning_rate(self, value):
            self.value = value

    learners = [LocalLearner(), LocalLearner()]
    records = [
        {"client": type("ClientStub", (), {"learners_ensemble": [learner]})()}
        for learner in learners
    ]

    aggregator._set_round_learning_rate(records)

    assert [learner.value for learner in learners] == pytest.approx([0.005, 0.005])
