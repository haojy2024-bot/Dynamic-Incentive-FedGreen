"""Independent manuscript identities in unscaled physical-carbon units."""
import itertools
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from incentive import IncentiveConfig, dynamic_training_strength, green_payment, cardinality_knapsack_fptas
from utility_accounting import validate_paper_alignment


def _fixture():
    cfg = IncentiveConfig(mechanism="Fair-Incentive-FedGreen", carbon_utility_scale=.005,
                          platform_value_max=500., saturation_xi=100.)
    a, theta, d, c = 40., .5, .8, .7
    p = dynamic_training_strength(d, .005*a*theta, c, alpha=cfg.alpha, beta=cfg.beta)
    carbon = a*theta*p*p
    transfer = green_payment(d, p, .005*carbon, c, 0, cfg)
    rows = pd.DataFrame([dict(available=1, selected=1, theta_i=theta, g_i=theta,
        a_i=a, F_i=.02, H_i=.03, c_i=c, d_i=d, p_i=p,
        carbon=carbon, candidate_carbon=carbon, candidate_carbon_cost=.005*carbon,
        candidate_contribution=d*p, candidate_payment=transfer,
        candidate_private_cost=c*p*p+.05, candidate_utility=transfer-c*p*p-.05)])
    config = {"incentive_config": vars(cfg), "paper_alignment": {
        "version": "original_symbols_20260907", "symbols": cfg.paper_symbol_parameters(),
        "carbon_basis": "unscaled_C_i", "contribution_basis": "Q_FL_cumulative"}}
    return cfg, config, rows


def test_original_response_maximizes_physical_unit_utility_on_dense_grid():
    cfg, config, rows = _fixture()
    assert validate_paper_alignment(config, rows)
    r = rows.iloc[0]
    beta = cfg.paper_symbol_parameters()["beta"]
    assert beta == .0025
    assert cfg.paper_symbol_parameters()["mu"] == .005
    grid = np.linspace(cfg.p_min, cfg.p_max, 10001)
    utility = cfg.alpha*r.d_i*grid-beta*r.a_i*r.theta_i*grid**2-r.c_i*grid**2-r.F_i-r.H_i
    assert r.candidate_utility >= utility.max()-1e-12


@pytest.mark.parametrize("mutation", ["beta", "mu", "theta", "energy", "response", "availability"])
def test_symbol_audit_rejects_unit_or_response_mismatch(mutation):
    _, config, rows = _fixture()
    if mutation in {"beta", "mu"}:
        config["paper_alignment"]["symbols"][mutation] *= 200
    else:
        field = {"theta": "theta_i", "energy": "a_i", "response": "p_i", "availability": "available"}[mutation]
        rows.loc[0, field] = 0
    with pytest.raises(ValueError):
        validate_paper_alignment(config, rows)


def test_legacy_package_is_not_labeled_symbol_audited():
    assert validate_paper_alignment({}) is False


def test_unselected_client_has_zero_C_i_but_nonzero_conditional_carbon():
    _, config, rows = _fixture()
    rows.loc[0, 'selected'] = 0
    with pytest.raises(ValueError, match='C_i=x_i'):
        validate_paper_alignment(config, rows)
    rows.loc[0, 'carbon'] = 0.
    assert validate_paper_alignment(config, rows)


def test_no_data_reward_response_matches_reward_free_payment():
    config = IncentiveConfig(mechanism="Fair-Incentive-FedGreen", ablation="no_data_reward")
    p = dynamic_training_strength(.8, .2, .7, no_data_reward=True)
    grid = np.linspace(config.p_min, config.p_max, 1001)
    values = [green_payment(.8, x, .2*x*x, .7, 0, config)-.7*x*x for x in grid]
    actual = green_payment(.8, p, .2*p*p, .7, 0, config)-.7*p*p
    assert p == config.p_min
    assert actual >= max(values)-1e-12


def test_tiny_payments_do_not_relax_hard_budget():
    rows = [dict(client_id=i, payment=5e-13, drift_value_positive=10.) for i in range(2)]
    selected, _ = cardinality_knapsack_fptas(rows, 7.5e-13, 2, .1)
    assert len(selected) == 1


def test_solver_bound_against_enumeration_across_cost_scales():
    rng = random.Random(1234)
    for scale in [1., 1e-13]:
        for _ in range(20):
            rows = [dict(client_id=i, payment=rng.randint(0, 8)*scale,
                         drift_value_positive=rng.uniform(.1, 20.)) for i in range(7)]
            budget = 12*scale
            selected, diag = cardinality_knapsack_fptas(rows, budget, 3, .1)
            optimum = max(sum(r["drift_value_positive"] for r in subset)
                          for k in range(4) for subset in itertools.combinations(rows, k)
                          if sum(r["payment"] for r in subset) <= budget)
            assert sum(r["payment"] for r in selected) <= budget
            assert diag["objective"] >= .9*optimum-1e-10
