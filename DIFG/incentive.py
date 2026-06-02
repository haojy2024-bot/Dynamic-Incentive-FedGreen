"""Dynamic Incentive-FedGreen mechanism utilities.

This module keeps the paper-facing mechanism formulas separate from the
training loop so experiments can change parameters without rewriting the
federated learning code.
"""
from dataclasses import dataclass
import math
import random

import numpy as np


INCENTIVE_MECHANISMS = {
    "FedAvg-Random",
    "FjORD",
    "FedGreen",
    "LowCarbon-First",
    "DataValue-First",
    "CarbonAware-Selection",
    "Incentive-FedGreen",
    "Fair-Incentive-FedGreen",
}


@dataclass
class IncentiveConfig:
    mechanism: str = "FedGreen"
    alpha: float = 1.0
    beta: float = 0.5
    gamma: float = 0.0
    round_budget: float = 100.0
    total_budget: float = 10000.0
    p_min: float = 0.2
    p_max: float = 1.0
    payment_base: float = 0.0
    epsilon: float = 1e-8
    carbon_mode: str = "periodic"
    cost_mode: str = "grouped"
    availability_mode: str = "grouped"
    selection_rule: str = "rank"
    ablation: str = "none"
    model_size: float = 8.0
    upload_rate: float = 41.0
    download_rate: float = 10.0
    router_energy: float = 4.0
    client_comm_energy: float = 10.0
    number_epochs: int = 1
    frequency: float = 2000.0
    number_samples: int = 6000
    workload: float = 2.0

    @property
    def no_carbon_penalty(self):
        return self.ablation == "no_carbon_penalty"

    @property
    def no_data_reward(self):
        return self.ablation == "no_data_reward"

    @property
    def no_individual_rationality(self):
        return self.ablation == "no_individual_rationality"

    @property
    def no_fairness(self):
        return self.ablation == "no_fairness"

    @property
    def fixed_model_size(self):
        return self.ablation == "fixed_model_size" or self.mechanism == "FedAvg-Random"

    @property
    def fixed_carbon(self):
        return self.ablation == "fixed_carbon"


def clip(value, lower, upper):
    return max(lower, min(upper, value))


def dynamic_training_strength(
        data_value,
        carbon_intensity,
        private_cost,
        alpha=1.0,
        beta=0.5,
        p_min=0.2,
        p_max=1.0,
        no_data_reward=False,
        no_carbon_penalty=False,
        fixed_model_size=False
):
    """Compute p_i(t)=clip(alpha*d_i(t)/(2*(beta*g_i(t)+c_i)))."""
    if fixed_model_size:
        return p_max

    d_i = 1.0 if no_data_reward else max(float(data_value), 0.0)
    beta_i = 0.0 if no_carbon_penalty else float(beta)
    denominator = 2.0 * (beta_i * max(float(carbon_intensity), 0.0) + max(float(private_cost), 0.0))
    if denominator <= 0:
        return p_max

    return clip(alpha * d_i / denominator, p_min, p_max)


def carbon_delta(round_idx, client_id, mode="periodic", rng=None):
    if mode == "fixed":
        return 0.0
    if rng is None:
        rng = random.Random(round_idx * 1000003 + client_id)
    if mode == "uniform":
        return rng.uniform(-0.15, 0.15)

    periodic = 0.12 * math.sin(2.0 * math.pi * round_idx / 24.0 + client_id * 0.37)
    noise = rng.uniform(-0.05, 0.05)
    return periodic + noise


def update_dynamic_carbon(base_carbon_intensity, round_idx, client_id, mode="periodic", rng=None):
    delta = carbon_delta(round_idx, client_id, mode=mode, rng=rng)
    return max(1e-8, float(base_carbon_intensity) * (1.0 + delta))


def green_payment(data_value, p_i, carbon_intensity, private_cost, selected_count, config):
    reward_data = 0.0 if config.no_data_reward else config.alpha * data_value * p_i
    carbon_penalty = 0.0 if config.no_carbon_penalty else config.beta * carbon_intensity * (p_i ** 2)
    fairness = 0.0
    if config.mechanism == "Fair-Incentive-FedGreen" and not config.no_fairness:
        fairness = config.gamma / (1.0 + selected_count)
    return max(0.0, config.payment_base + reward_data - carbon_penalty + fairness)


def client_utility(payment, private_cost, p_i):
    return float(payment) - float(private_cost) * (float(p_i) ** 2)


def minmax_normalize(values, epsilon=1e-8):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return values
    span = values.max() - values.min()
    if span <= epsilon:
        return np.ones_like(values)
    return (values - values.min()) / (span + epsilon)


def green_scores(records, epsilon=1e-8, fairness_enabled=False):
    """Return normalized green contribution scores for candidate records."""
    if not records:
        return []
    contributions = minmax_normalize([r["contribution"] for r in records], epsilon)
    costs = minmax_normalize([r["carbon"] + r["private_cost_term"] + r["payment"] for r in records], epsilon)
    scores = []
    for idx, record in enumerate(records):
        score = contributions[idx] / (costs[idx] + epsilon)
        if fairness_enabled:
            score += record.get("fairness_bonus", 0.0)
        scores.append(float(score))
    return scores


def participation_gini(counts):
    counts = np.asarray(counts, dtype=float)
    if counts.size == 0 or counts.sum() == 0:
        return 0.0
    sorted_counts = np.sort(counts)
    n = sorted_counts.size
    numerator = np.sum((2 * np.arange(1, n + 1) - n - 1) * sorted_counts)
    return float(numerator / (n * sorted_counts.sum()))


def group_min_participation(clients):
    groups = {}
    for client in clients:
        groups.setdefault(getattr(client, "carbon_group", "unknown"), []).append(getattr(client, "selected_count", 0))
    if not groups:
        return 0.0
    total_rounds = max(1, max(max(values) for values in groups.values()) if groups else 1)
    group_rates = [min(values) / total_rounds for values in groups.values() if values]
    return min(group_rates) if group_rates else 0.0
