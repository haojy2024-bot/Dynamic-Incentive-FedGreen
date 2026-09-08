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
    "Oort",
    "FjORD",
    "FedGreen",
    "CAFE",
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
    selection_rule: str = "fptas"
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
    total_rounds: int = 1
    platform_value_max: float = 100.0
    saturation_xi: float = 10.0
    platform_carbon_weight: float = 1.0
    lyapunov_nu: float = 1.0
    average_budget: float = -1.0
    min_participation_rate: float = 0.05
    fptas_epsilon: float = 0.1
    fptas_additive_tolerance: float = 10.0
    adaptive_fptas: bool = True
    carbon_utility_scale: float = 0.01
    oort_exploration_rate: float = 0.2
    oort_system_penalty: float = 2.0
    oort_preferred_duration: float = -1.0
    oort_pacer_step: float = 0.1
    oort_pacer_window: int = 5
    oort_duration_ema: float = 0.5
    cafe_utility_weight: float = 1.0
    cafe_carbon_budget_ratio: float = 0.7
    cafe_initial_queue: float = 0.1
    min_selected_clients: int = 0
    min_model_coverage: float = 0.0
    utility_guard: str = "none"
    min_round_platform_utility: float = 0.0
    lr_schedule_clock: str = "local_update"
    fixed_participation_cost: float = 0.0
    privacy_opportunity_cost: float = 0.0
    offload_client_models: bool = False

    def __post_init__(self):
        if self.mechanism not in INCENTIVE_MECHANISMS:
            raise ValueError(f"unsupported dynamic mechanism: {self.mechanism}")
        if self.total_rounds < 1:
            raise ValueError("total_rounds must be at least 1")
        if self.saturation_xi <= 0 or self.platform_value_max <= 0:
            raise ValueError("platform benefit parameters must be positive")
        if self.platform_carbon_weight <= 0 or self.lyapunov_nu <= 0:
            raise ValueError("platform weights must be positive")
        if not 0 < self.fptas_epsilon < 1:
            raise ValueError("fptas_epsilon must lie in (0, 1)")
        if self.fptas_additive_tolerance <= 0:
            raise ValueError("fptas_additive_tolerance must be positive")
        if not 0 <= self.min_participation_rate <= 1:
            raise ValueError("min_participation_rate must lie in [0, 1]")
        if self.carbon_utility_scale <= 0:
            raise ValueError("carbon_utility_scale must be positive")
        if not 0 <= self.oort_exploration_rate <= 1:
            raise ValueError("oort_exploration_rate must lie in [0, 1]")
        if self.oort_system_penalty < 0 or self.oort_pacer_step <= 0:
            raise ValueError("Oort system parameters must be non-negative")
        if self.oort_pacer_window < 1 or not 0 < self.oort_duration_ema <= 1:
            raise ValueError("Oort pacer window and duration EMA are invalid")
        if self.cafe_utility_weight <= 0:
            raise ValueError("cafe_utility_weight must be positive")
        if not 0 < self.cafe_carbon_budget_ratio <= 1:
            raise ValueError("cafe_carbon_budget_ratio must lie in (0, 1]")
        if self.cafe_initial_queue < 0:
            raise ValueError("cafe_initial_queue must be non-negative")
        if self.min_selected_clients < 0:
            raise ValueError("min_selected_clients must be non-negative")
        if not 0 <= self.min_model_coverage <= 1:
            raise ValueError("min_model_coverage must lie in [0, 1]")
        if self.utility_guard not in {"none", "exact_prune", "skip_round"}:
            raise ValueError("utility_guard must be none, exact_prune, or skip_round")
        if self.min_round_platform_utility < 0:
            raise ValueError("min_round_platform_utility must be non-negative")
        if self.selection_rule != "fptas_stable" and (
                self.min_selected_clients > 0 or self.min_model_coverage > 0
        ):
            raise ValueError(
                "minimum-count/model-coverage fill constraints are supported only by the "
                "compatibility rule fptas_stable"
            )
        if self.fixed_participation_cost < 0 or self.privacy_opportunity_cost < 0:
            raise ValueError("fixed and privacy/opportunity costs must be non-negative")
        if self.lr_schedule_clock not in {"global_round", "local_update"}:
            raise ValueError("lr_schedule_clock must be global_round or local_update")
        if (
                self.mechanism in {"Incentive-FedGreen", "Fair-Incentive-FedGreen"}
                and not self.no_carbon_penalty
                and not 0 <= self.beta < self.platform_carbon_weight
        ):
            raise ValueError("incentive_beta must satisfy 0 <= beta < platform_carbon_weight")

    @property
    def uses_fptas(self):
        return (
            self.mechanism in {"Incentive-FedGreen", "Fair-Incentive-FedGreen"}
            and self.selection_rule in {"fptas", "fptas_stable"}
        )

    @property
    def uses_stable_fptas(self):
        return self.uses_fptas and self.selection_rule == "fptas_stable"

    @property
    def utility_guard_enabled(self):
        return self.uses_fptas and self.utility_guard != "none"

    @property
    def fairness_queue_enabled(self):
        return (
            self.mechanism == "Fair-Incentive-FedGreen"
            and not self.no_fairness
            and self.min_participation_rate > 0
        )

    @property
    def average_budget_target(self):
        if self.average_budget > 0:
            return min(self.average_budget, self.round_budget)
        return min(self.round_budget, self.total_budget / self.total_rounds)

    def paper_symbol_parameters(self):
        """Original manuscript symbols; beta/mu price unscaled C_i(t).

        CLI beta and platform_carbon_weight multiply carbon_cost instead.
        Never apply carbon_utility_scale a second time to these paper values.
        phi is inactive in Eq. (13), even for archived nonzero gamma settings.
        """
        return {
            "alpha": 0.0 if self.no_data_reward else self.alpha,
            "beta": 0.0 if self.no_carbon_penalty else self.beta * self.carbon_utility_scale,
            "mu": self.platform_carbon_weight * self.carbon_utility_scale,
            "phi": 0.0,
            "t_0": self.payment_base,
            "V_max": self.platform_value_max,
            "xi": self.saturation_xi,
            "nu": self.lyapunov_nu,
            "p_min": self.p_min,
            "p_max": self.p_max,
        }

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
        return (
            self.ablation == "fixed_model_size"
            or self.mechanism in {"FedAvg-Random", "Oort", "CAFE"}
        )

    @property
    def baseline_variant(self):
        if self.mechanism == "Oort":
            return "oort_adapted_common_client_environment"
        if self.mechanism == "CAFE":
            return "cafe_adapted_cardinality_greedy"
        return "native"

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
    """Compute the conditional utility-maximizing training strength.

    ``carbon_intensity`` is the round-specific carbon coefficient on ``p_i^2``
    after conversion to the common utility scale used by beta and private_cost.
    """
    if fixed_model_size:
        return p_max

    d_i = max(float(data_value), 0.0)
    reward_alpha = 0.0 if no_data_reward else float(alpha)
    beta_i = 0.0 if no_carbon_penalty else float(beta)
    denominator = 2.0 * (beta_i * max(float(carbon_intensity), 0.0) + max(float(private_cost), 0.0))
    if denominator <= 0:
        return p_max

    return clip(reward_alpha * d_i / denominator, p_min, p_max)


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
    """Return the paper-aligned raw transfer T_i(t).

    Long-term participation fairness is enforced only by the participation
    deficit queue.  ``selected_count`` and ``config.gamma`` remain in the
    signature solely so archived experiment code can call this function, but
    neither term is part of the DICFL payment rule. The legacy argument name
    ``carbon_intensity`` here means scaled C_i(t), INCLUDING p_i^2; unlike
    dynamic_training_strength it is not the full-width quadratic coefficient,
    and unlike the paper theta_i(t) it is not physical carbon intensity.
    """
    reward_data = 0.0 if config.no_data_reward else config.alpha * data_value * p_i
    carbon_penalty = 0.0 if config.no_carbon_penalty else config.beta * carbon_intensity
    return config.payment_base + reward_data - carbon_penalty


def client_utility(
        payment,
        private_cost,
        p_i,
        fixed_participation_cost=0.0,
        privacy_opportunity_cost=0.0,
):
    """Return U_i(t)=T_i(t)-c_i p_i(t)^2-F_i-H_i."""
    return (
        float(payment)
        - float(private_cost) * (float(p_i) ** 2)
        - float(fixed_participation_cost)
        - float(privacy_opportunity_cost)
    )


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


def saturating_benefit(cumulative_contribution, value_max, saturation_xi):
    """Eq. (9): B(Q_FL); Q_FL is contribution, never physical carbon C_FL."""
    cumulative_contribution = max(float(cumulative_contribution), 0.0)
    return float(value_max) * cumulative_contribution / (cumulative_contribution + float(saturation_xi))


def marginal_benefit_weight(cumulative_contribution, value_max, saturation_xi):
    denominator = max(float(cumulative_contribution), 0.0) + float(saturation_xi)
    return float(value_max) * float(saturation_xi) / (denominator ** 2)


def exact_round_model_benefit(cumulative_contribution, round_contribution, value_max, saturation_xi):
    """Eq. (12a): B(Q_FL(t))-B(Q_FL(t-1)); empty rounds have zero gain.

    Fixed posted-price parameters induce conditional client best responses;
    neither this accounting identity nor the FPTAS implies a leader-price or
    multi-round global optimum.
    """
    before = saturating_benefit(cumulative_contribution, value_max, saturation_xi)
    after = saturating_benefit(
        float(cumulative_contribution) + max(float(round_contribution), 0.0),
        value_max,
        saturation_xi,
    )
    return after - before


def exact_round_platform_utility(
        cumulative_contribution,
        round_contribution,
        round_carbon_cost,
        round_payment,
        value_max,
        saturation_xi,
        carbon_weight,
):
    """Return the exact platform surplus of one candidate set."""
    benefit = exact_round_model_benefit(
        cumulative_contribution,
        round_contribution,
        value_max,
        saturation_xi,
    )
    return (
        benefit
        - float(carbon_weight) * float(round_carbon_cost)
        - float(round_payment)
    )


def linearized_green_value(contribution, carbon_cost, payment, omega, carbon_weight):
    return (
        float(omega) * float(contribution)
        - float(carbon_weight) * float(carbon_cost)
        - float(payment)
    )


def drift_plus_penalty_value(
        linearized_value,
        payment,
        budget_queue,
        participation_queue,
        lyapunov_nu,
):
    return (
        float(lyapunov_nu) * float(linearized_value)
        - float(budget_queue) * float(payment)
        + float(participation_queue)
    )


def update_budget_queue(queue, round_payment, average_budget):
    return max(0.0, float(queue) + float(round_payment) - float(average_budget))


def update_participation_queue(queue, min_rate, eligible, selected):
    """Update fairness debt conditional on current-round eligibility.

    Eligibility means the client is available and its conditional response
    satisfies IR, payment feasibility and (when enabled) utility-safe admission.
    This is not the paper's e_i(t), which denotes availability alone.
    An unavailable or infeasible client therefore cannot accumulate debt for
    service that the mechanism is unable to provide.
    """
    arrival = float(min_rate) * int(bool(eligible))
    service = int(bool(selected))
    return max(0.0, float(queue) + arrival - service)


def adaptive_fptas_epsilon(max_epsilon, additive_tolerance, max_items, max_value):
    max_epsilon = float(max_epsilon)
    if max_items <= 0 or max_value <= 0:
        return max_epsilon
    epsilon = min(max_epsilon, float(additive_tolerance) / (int(max_items) * float(max_value)))
    return max(epsilon, 1e-12)


def _prune_knapsack_states(states):
    """Remove states dominated by a higher-value state with no larger cost."""
    pruned = {}
    best_cost = math.inf
    for value in sorted(states, reverse=True):
        cost, selected = states[value]
        if cost < best_cost:
            pruned[value] = (cost, selected)
            best_cost = cost
    return pruned


def cardinality_knapsack_fptas(
        records,
        budget,
        max_items,
        epsilon,
        value_key="drift_value_positive",
        cost_key="payment",
):
    """Solve the non-negative K-item knapsack surrogate by value scaling.

    Returns the selected records and diagnostics for the realized surrogate
    objective. Candidate order is deterministic, which keeps experiments
    reproducible when several scaled states have the same value.
    """
    budget = max(float(budget), 0.0)
    max_items = max(int(max_items), 0)
    epsilon = float(epsilon)
    if not 0 < epsilon < 1:
        raise ValueError("epsilon must lie in (0, 1)")

    feasible = [
        record for record in records
        if 0.0 <= float(record.get(cost_key, 0.0)) <= budget
        and float(record.get(value_key, 0.0)) > 0.0
    ]
    feasible.sort(key=lambda record: record.get("client_id", 0))
    if not feasible or max_items == 0:
        return [], {
            "candidate_count": len(feasible),
            "epsilon": epsilon,
            "kappa": 0.0,
            "objective": 0.0,
            "scaled_objective": 0,
        }

    max_items = min(max_items, len(feasible))
    max_value = max(float(record[value_key]) for record in feasible)
    kappa = epsilon * max_value / len(feasible)
    scaled_values = [int(math.floor(float(record[value_key]) / kappa)) for record in feasible]

    states = [dict() for _ in range(max_items + 1)]
    states[0][0] = (0.0, ())
    for item_idx, (record, scaled_value) in enumerate(zip(feasible, scaled_values)):
        item_cost = float(record[cost_key])
        upper_k = min(max_items, item_idx + 1)
        for selected_count in range(upper_k, 0, -1):
            previous_states = list(states[selected_count - 1].items())
            current_states = dict(states[selected_count])
            for value, (cost, selected_indices) in previous_states:
                new_cost = cost + item_cost
                if new_cost > budget:
                    continue
                new_value = value + scaled_value
                incumbent = current_states.get(new_value)
                if incumbent is None or new_cost < incumbent[0]:
                    current_states[new_value] = (new_cost, selected_indices + (item_idx,))
            states[selected_count] = _prune_knapsack_states(current_states)

    best_value = 0
    best_cost = 0.0
    best_indices = ()
    for selected_count in range(max_items + 1):
        for value, (cost, selected_indices) in states[selected_count].items():
            if value > best_value or (value == best_value and cost < best_cost):
                best_value = value
                best_cost = cost
                best_indices = selected_indices

    selected = [feasible[idx] for idx in best_indices]
    objective = sum(float(record[value_key]) for record in selected)
    return selected, {
        "candidate_count": len(feasible),
        "epsilon": epsilon,
        "kappa": kappa,
        "objective": objective,
        "scaled_objective": best_value,
        "payment": best_cost,
    }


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
