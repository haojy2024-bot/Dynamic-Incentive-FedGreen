import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import Carbon
from incentive import IncentiveConfig, dynamic_training_strength, green_payment, client_utility


def test_dynamic_training_strength_monotonic_in_data_value():
    low = dynamic_training_strength(0.5, carbon_intensity=0.5, private_cost=0.5, alpha=1.0, beta=0.5)
    high = dynamic_training_strength(1.0, carbon_intensity=0.5, private_cost=0.5, alpha=1.0, beta=0.5)
    assert high >= low


def test_dynamic_training_strength_monotonic_in_carbon_and_cost():
    base = dynamic_training_strength(1.0, carbon_intensity=0.2, private_cost=0.2, alpha=1.0, beta=0.5)
    high_carbon = dynamic_training_strength(1.0, carbon_intensity=1.0, private_cost=0.2, alpha=1.0, beta=0.5)
    high_cost = dynamic_training_strength(1.0, carbon_intensity=0.2, private_cost=1.0, alpha=1.0, beta=0.5)
    assert high_carbon <= base
    assert high_cost <= base


def test_payment_utility_and_budget_filter_inputs_are_consistent():
    config = IncentiveConfig(mechanism="Incentive-FedGreen", alpha=2.0, beta=0.1, payment_base=0.5)
    p_i = dynamic_training_strength(1.0, carbon_intensity=0.2, private_cost=0.2, alpha=2.0, beta=0.1)
    payment = green_payment(1.0, p_i, carbon_intensity=0.2, private_cost=0.2, selected_count=0, config=config)
    utility = client_utility(payment, private_cost=0.2, p_i=p_i)
    assert payment >= 0
    assert utility >= 0


def test_carbon_records_follow_p_squared_scaling():
    full = Carbon.carbonEmissionRecords(8, 41, 10, 4, 10, 1, 1, 2000, 6000, 2, [1.0], [65], [0.5])[0]
    half = Carbon.carbonEmissionRecords(8, 41, 10, 4, 10, 1, 1, 2000, 6000, 2, [0.5], [65], [0.5])[0]
    assert half["communication_carbon"] == full["communication_carbon"] * 0.25
    assert half["computation_carbon"] == full["computation_carbon"] * 0.25
