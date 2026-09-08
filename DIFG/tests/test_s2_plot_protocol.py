from pathlib import Path
import sys

import pandas as pd
from matplotlib.figure import Figure

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.analyze_s2_theory_aligned_single_seed import make_figures


def test_accuracy_plots_separate_datasets_and_show_low_accuracy(tmp_path, monkeypatch):
    summaries, rounds = [], []
    for dataset, accuracy in [('cifar10', .16), ('emnist', .71)]:
        summaries.append(dict(dataset=dataset, seed=1234, method='Oort',
                              final_accuracy=accuracy, total_carbon=10.))
        for t in [1, 2]:
            rounds.append(dict(dataset=dataset, seed=1234, method='Oort', display_method='Oort',
                round=t, accuracy=accuracy, model_benefit=1., carbon_cost=.1, total_carbon=5.,
                round_payment=0., round_payment_aligned=.1, platform_utility=.9,
                platform_utility_aligned=.8, cumulative_platform_utility_aligned=.8*t,
                platform_utility_aligned_rolling_mean_5=.8))
    observed = {}
    def inspect_save(fig, path, **kwargs):
        name = Path(path).name
        if name.startswith('accuracy_curves'):
            axis = fig.axes[0]
            observed[name] = list(axis.lines[0].get_ydata())
            assert len(axis.lines) == 1
            assert list(axis.lines[0].get_xdata()) == [1, 2]
            assert axis.get_ylim() == (0., 1.)
            assert axis.get_legend_handles_labels()[1] == ['Oort (adapted)']
        elif name.startswith('accuracy_carbon_comparison'):
            assert fig.axes[0].get_xlim() == (0., 1.)
    monkeypatch.setattr(Figure, 'savefig', inspect_save)
    frame = pd.DataFrame(rounds)
    make_figures(pd.DataFrame(summaries), frame, frame, tmp_path)
    assert observed == {'accuracy_curves_cifar10_seed1234.png': [.16, .16],
                        'accuracy_curves_emnist_seed1234.png': [.71, .71]}
