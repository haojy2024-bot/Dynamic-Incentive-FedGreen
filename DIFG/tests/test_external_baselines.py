import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
import torch

from aggregator import FjordAggregator
from baseline_selection import (
    facility_location_utility,
    oort_client_score,
    select_cafe_records,
    select_oort_records,
    update_cafe_carbon_queue,
)
from incentive import IncentiveConfig


def test_external_baselines_are_registered_and_use_full_training_strength():
    assert IncentiveConfig(mechanism="Oort").fixed_model_size
    assert IncentiveConfig(mechanism="CAFE").fixed_model_size
    assert "adapted" in IncentiveConfig(mechanism="Oort").baseline_variant
    assert "adapted" in IncentiveConfig(mechanism="CAFE").baseline_variant


def test_oort_score_penalizes_stragglers_and_selection_explores_fast_clients():
    fast_score, _ = oort_client_score(10.0, 1.0, 1.0, 2.0, 10, 2)
    slow_score, _ = oort_client_score(10.0, 2.0, 1.0, 2.0, 10, 2)
    assert fast_score > slow_score

    records = [
        {
            "client_id": 0,
            "oort_explored": True,
            "selection_score": 10.0,
            "estimated_duration": 2.0,
        },
        {
            "client_id": 1,
            "oort_explored": True,
            "selection_score": 5.0,
            "estimated_duration": 1.0,
        },
        {
            "client_id": 2,
            "oort_explored": False,
            "selection_score": 0.0,
            "estimated_duration": 0.5,
        },
    ]
    selected = select_oort_records(records, max_items=2, exploration_rate=0.5)
    assert {record["client_id"] for record in selected} == {0, 2}


def test_cafe_prefers_representative_clients_and_updates_carbon_queue():
    records = [
        {
            "client_id": 0,
            "data_signature": [1.0, 0.0],
            "carbon_cost": 1.0,
        },
        {
            "client_id": 1,
            "data_signature": [0.9, 0.1],
            "carbon_cost": 1.0,
        },
        {
            "client_id": 2,
            "data_signature": [0.0, 1.0],
            "carbon_cost": 1.0,
        },
    ]
    selected, diagnostics = select_cafe_records(
        records,
        max_items=2,
        utility_weight=2.0,
        carbon_queue=0.1,
    )
    assert len(selected) == 2
    assert facility_location_utility(selected, records) > 2.5
    assert diagnostics["carbon_cost"] == pytest.approx(2.0)
    assert update_cafe_carbon_queue(0.5, 3.0, 2.0) == pytest.approx(1.5)


class _LinearLearner:
    def __init__(self, value):
        self.model = torch.nn.Linear(1, 1, bias=False)
        self.model.p = 1.0
        self.device = torch.device("cpu")
        with torch.no_grad():
            self.model.weight.fill_(value)


class _SelectedClient:
    def __init__(self, value, n_samples):
        self.learners_ensemble = [_LinearLearner(value)]
        self.n_train_samples = n_samples


def test_selected_only_aggregation_uses_normalized_sample_weights():
    aggregator = FjordAggregator.__new__(FjordAggregator)
    aggregator.global_learners_ensemble = [_LinearLearner(0.0)]
    selected_records = [
        {"client": _SelectedClient(1.0, 1)},
        {"client": _SelectedClient(3.0, 3)},
    ]
    aggregator._aggregate_selected_records(selected_records)
    weight = aggregator.global_learners_ensemble[0].model.weight.item()
    assert weight == pytest.approx(2.5)


def test_empty_selection_keeps_global_model_unchanged():
    aggregator = FjordAggregator.__new__(FjordAggregator)
    aggregator.global_learners_ensemble = [_LinearLearner(4.0)]
    aggregator._aggregate_selected_records([])
    assert aggregator.global_learners_ensemble[0].model.weight.item() == pytest.approx(4.0)
