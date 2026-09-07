import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_incentive_benchmark_suite as suite
from scripts.analyze_s2_theory_aligned_single_seed import _matches_configured_horizons


def test_default_suite_builds_ten_current_protocol_commands(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['suite', '--dry_run'])
    args, extra = suite.parse_args()
    commands = [suite._build_command(args, dataset, method, 1234, 'dry-run', 'task', extra)
                for dataset in args.datasets.split(',') for method in args.mechanisms.split(',')]
    assert args.seeds == '1234'
    assert len(commands) == 10
    for command in commands:
        for flag, value in {'--seed':'1234', '--n_rounds':'80', '--total_budget':'8000.0',
                            '--utility_guard':'exact_prune', '--selection_rule':'fptas',
                            '--platform_value_max':'500.0', '--saturation_xi':'100.0',
                            '--carbon_utility_scale':'0.005', '--lr_schedule_clock':'global_round'}.items():
            assert command[command.index(flag)+1] == value


@pytest.mark.parametrize('horizon', [80, 100])
def test_history_checks_configured_horizon_and_rejects_truncation(horizon):
    frame = pd.DataFrame({'run_id':['r']*horizon, 'round':range(1, horizon+1)})
    configs = [{'run_id':'r', 'arguments':{'n_rounds':horizon}}]
    assert _matches_configured_horizons(frame, configs)
    assert not _matches_configured_horizons(frame.iloc[:-1], configs)


def test_old_run_cut_to_80_is_not_a_complete_100_round_run():
    frame = pd.DataFrame({'run_id':['r']*80, 'round':range(1,81)})
    assert not _matches_configured_horizons(frame, [{'run_id':'r', 'arguments':{'n_rounds':100}}])
