import hashlib
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utility_accounting import build_settled_rounds, verify_run_artifacts, validate_round_history
from incentive import exact_round_model_benefit, saturating_benefit


def fixture_frames():
    config = {"r": {"incentive_config": {"payment_base": 0.1, "alpha": 1.0, "beta": 0.5, "ablation": "none"}}}
    g = pd.DataFrame([
        dict(run_id="r", round=1, method="FedGreen", selected_clients=2, round_contribution=3., carbon_cost=1., model_benefit=10., platform_carbon_weight=1., round_payment=0.),
        dict(run_id="r", round=2, method="FedGreen", selected_clients=1, round_contribution=1., carbon_cost=.4, model_benefit=2., platform_carbon_weight=1., round_payment=0.),
    ])
    c = pd.DataFrame([
        dict(run_id="r", round=1, client_id=0, selected=1, d_i=2., p_i=1., candidate_contribution=2., candidate_carbon_cost=.6, payment=0., carbon_cost=.6),
        dict(run_id="r", round=1, client_id=1, selected=1, d_i=1., p_i=1., candidate_contribution=1., candidate_carbon_cost=.4, payment=0., carbon_cost=.4),
        dict(run_id="r", round=2, client_id=0, selected=0, d_i=2., p_i=1., candidate_contribution=2., candidate_carbon_cost=.6, payment=0., carbon_cost=0.),
        dict(run_id="r", round=2, client_id=1, selected=1, d_i=1., p_i=1., candidate_contribution=1., candidate_carbon_cost=.4, payment=0., carbon_cost=.4),
    ])
    return g, c, config


def test_complete_client_settlement_matches_round_identity():
    g, c, config = fixture_frames()
    a = build_settled_rounds(g, config, clients=c)
    b = build_settled_rounds(g, config, source="round")
    assert a.round_payment_aligned.tolist() == pytest.approx([2.7, .9])
    assert a.platform_utility_aligned.tolist() == pytest.approx(b.platform_utility_aligned.tolist())
    assert not b.client_audit_performed.any()
    assert not b.paper_symbol_audit_performed.any()
    assert not a.paper_symbol_audit_performed.any()  # No mapping in historical fixture.


@pytest.mark.parametrize("mutation", ["tail", "missing_value", "duplicate", "missing_selected"])
def test_partial_client_logs_never_turn_missing_payment_into_zero(mutation):
    g, c, config = fixture_frames()
    if mutation == "tail":
        c = c.iloc[:2].copy()
    elif mutation == "missing_value":
        c.loc[3, "d_i"] = float("nan")
    elif mutation == "duplicate":
        c = pd.concat([c, c.iloc[[0]]])
    else:
        c.loc[3, "selected"] = 0
    with pytest.raises(ValueError):
        build_settled_rounds(g, config, clients=c)


def test_empty_rounds_are_zero_but_require_full_client_coverage():
    g, c, config = fixture_frames()
    g.loc[1, ["selected_clients", "round_contribution", "carbon_cost", "model_benefit"]] = 0
    c.loc[c['round'].eq(2), ["selected", "payment", "carbon_cost"]] = 0
    out = build_settled_rounds(g, config, clients=c)
    assert out.loc[1, "platform_utility_aligned"] == 0


def test_round_settlement_detects_dicfl_payment_mismatch():
    g, _, config = fixture_frames()
    g['method'] = 'Fair-Incentive-FedGreen'
    with pytest.raises(ValueError, match="round_payment"):
        build_settled_rounds(g, config, source="round")


def test_ablation_is_respected_without_clipping_negative_transfer():
    g, _, config = fixture_frames()
    config['r']['incentive_config']['ablation'] = 'no_data_reward'
    out = build_settled_rounds(g, config, source="round")
    assert out.round_payment_aligned.tolist() == pytest.approx([-.3, -.1])


def test_integrity_gate_rejects_truncated_client_csv(monkeypatch):
    rows = []
    contents = {}
    for name in ['run_config.json', 'summary.csv', 'global_rounds.csv', 'client_rounds.csv']:
        blob = b'complete original bytes\n'
        contents[name] = blob
        rows.append(dict(relative_path=name, size_bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest()))
    monkeypatch.setattr(pd, 'read_csv', lambda path: pd.DataFrame(rows))
    contents['client_rounds.csv'] = b'complete'
    monkeypatch.setattr(Path, 'read_bytes', lambda path: contents[path.name])
    with pytest.raises(ValueError, match='integrity failed'):
        verify_run_artifacts(Path('fixture-run'))
    verify_run_artifacts(Path('fixture-run'), include_clients=False)


def test_incremental_benefit_telescopes_and_does_not_reward_empty_rounds():
    C, total = 0., 0.
    for q in [3., 0., 8., 2., 0.]:
        gain = exact_round_model_benefit(C, q, 500., 100.)
        if q == 0:
            assert gain == 0
        total += gain
        C += q
    assert total == pytest.approx(saturating_benefit(C, 500., 100.))


@pytest.mark.parametrize('mutation', ['unexpected_run', 'unselected_payment', 'candidate_carbon'])
def test_client_audit_rejects_inconsistent_execution(mutation):
    g, c, config = fixture_frames()
    if mutation == 'unexpected_run':
        c.loc[0, 'run_id'] = 'other'
    elif mutation == 'unselected_payment':
        c.loc[2, 'payment'] = 1.
    else:
        c.loc[0, 'carbon_cost'] = 99.
    with pytest.raises(ValueError):
        build_settled_rounds(g, config, clients=c)


@pytest.mark.parametrize('mutation', ['none', 'horizon', 'benefit', 'scale'])
def test_round_history_checks_horizon_and_economic_identities(mutation):
    g, _, config = fixture_frames()
    cfg = config['r']
    cfg['arguments'] = {'n_rounds': 2}
    cfg['incentive_config'].update(platform_value_max=500., saturation_xi=100., carbon_utility_scale=.005, platform_carbon_weight=1.)
    g['cumulative_contribution_before'] = [0., 3.]
    g['cumulative_contribution'] = [3., 4.]
    g['model_benefit'] = [500*3/103, 500*4/104-500*3/103]
    g['carbon_utility_scale'] = .005
    g['total_carbon'] = g.carbon_cost/.005
    g['platform_utility'] = g.model_benefit-g.carbon_cost
    summary = pd.DataFrame([{'total_payment': 0., 'platform_utility': g.platform_utility.sum()}])
    if mutation == 'horizon':g.loc[1, 'round'] = 3
    if mutation == 'benefit':g.loc[1, 'model_benefit'] = 500*4/104
    if mutation == 'scale':cfg['incentive_config']['carbon_utility_scale'] = .01
    if mutation == 'none':validate_round_history(g, cfg, summary)
    else:
        with pytest.raises(ValueError):validate_round_history(g, cfg, summary)
