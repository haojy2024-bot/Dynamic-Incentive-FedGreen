import os
import argparse


def args_to_string(args):
    """
    Transform experiment's arguments into a string
    :param args:
    :return: string
    """
    if args.decentralized:
        return f"{args.experiment}_decentralized"

    args_string = ""

    args_to_show = ["experiment", "method"]
    for arg in args_to_show:
        args_string = os.path.join(args_string, str(getattr(args, arg)))

    if args.locally_tune_clients:
        args_string += "_adapt"

    return args_string


def parse_args(args_list=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        'experiment',
        help='name of experiment',
        type=str
    )
    parser.add_argument(
        'method',
        help='the method to be used;'
             ' possible are  `Fjord`, `FedAvg`, `FedEM`, `local`, `FedProx`, `L2SGD`,'
             ' `pFedMe`, `AFL`, `FFL` and `clustered`;',
        type=str
    )
    parser.add_argument(
        '--decentralized',
        help='if chosen decentralized version is used,'
             'client are connected via an erdos-renyi graph of parameter p=0.5,'
             'the mixing matrix is obtained via FMMC (Fast Mixin Markov Chain),'
             'see https://web.stanford.edu/~boyd/papers/pdf/fmmc.pdf);'
             'can be combined with `method=FedEM`, in that case it is equivalent to `D-EM`;'
             'can not be used when method is `AFL` or `FFL`, in that case a warning is raised'
             'and decentralized is set to `False`;'
             'in all other cases D-SGD is used;',
        action='store_true'
    )
    parser.add_argument(
        '--sampling_rate',
        help='proportion of clients to be used at each round; default is 1.0',
        type=float,
        default=1.0
    )
    parser.add_argument(
        '--input_dimension',
        help='the dimension of one input sample; only used for synthetic dataset',
        type=int,
        default=None
    )
    parser.add_argument(
        '--output_dimension',
        help='the dimension of output space; only used for synthetic dataset',
        type=int,
        default=None
    )
    parser.add_argument(
        '--n_learners',
        help='number of learners_ensemble to be used with `FedEM`; ignored if method is not `FedEM`; default is 3',
        type=int,
        default=3
    )
    parser.add_argument(
        '--n_rounds',
        help='number of communication rounds; default is 1',
        type=int,
        default=1
    )
    parser.add_argument(
        '--bz',
        help='batch_size; default is 1',
        type=int,
        default=1
    )
    parser.add_argument(
        '--local_steps',
        help='number of local steps before communication; default is 1',
        type=int,
        default=1
    )
    parser.add_argument(
        '--log_freq',
        help='frequency of writing logs; defaults is 1',
        type=int,
        default=1
    )
    parser.add_argument(
        '--device',
        help='device to use, either cpu or cuda; default is cpu',
        type=str,
        default="cpu"
    )
    parser.add_argument(
        "--offload_client_models",
        help=(
            "keep client models on CPU and move only the currently trained client "
            "to the server device; supported by Fjord-based experiment methods"
        ),
        action="store_true",
    )
    parser.add_argument(
        '--optimizer',
        help='optimizer to be used for the training; default is sgd',
        type=str,
        default="sgd"
    )
    parser.add_argument(
        "--lr",
        type=float,
        help='learning rate; default is 1e-3',
        default=1e-3
    )
    parser.add_argument(
        "--lr_lambda",
        type=float,
        help='learning rate for clients weights; only used for agnostic FL; default is 0.',
        default=0.
    )
    parser.add_argument(
        "--lr_scheduler",
        help='learning rate decay scheme to be used;'
             ' possible are "sqrt", "linear", "cosine_annealing", "multi_step" and "constant" (no learning rate decay);'
             'default is "constant"',
        type=str,
        default="constant"
    )
    parser.add_argument(
        "--lr_schedule_clock",
        choices=("global_round", "local_update"),
        default="local_update",
        help="advance the learning-rate schedule by server round or by local update",
    )
    parser.add_argument(
        "--mu",
        help='proximal / penalty term weight, used when --optimizer=`prox_sgd` also used with L2SGD; default is `0.`',
        type=float,
        default=0
    )
    parser.add_argument(
        "--communication_probability",
        help='communication probability, only used with L2SGD',
        type=float,
        default=0.1
    )
    parser.add_argument(
        "--q",
        help='fairness hyper-parameter, ony used for FFL client; default is 1.',
        type=float,
        default=1.
    )
    parser.add_argument(
        "--locally_tune_clients",
        help='if selected, clients are tuned locally for one epoch before writing logs;',
        action='store_true'
    )
    parser.add_argument(
        '--validation',
        help='if chosen the validation part will be used instead of test part;'
             ' make sure to use `val_frac > 0` in `generate_data.py`;',
        action='store_true'
    )
    parser.add_argument(
        "--verbose",
        help='verbosity level, `0` to quiet, `1` to show global logs and `2` to show local logs; default is `0`;',
        type=int,
        default=0
    )
    parser.add_argument(
        "--logs_root",
        help='root path to write logs; if not passed, it is set using arguments',
        default=argparse.SUPPRESS
    )
    parser.add_argument(
        "--save_path",
        help='directory to save checkpoints once the training is over; if not specified checkpoints are not saved',
        default=argparse.SUPPRESS
    )
    parser.add_argument(
        "--seed",
        help='random seed',
        type=int,
        default=1234
    )
    parser.add_argument(
        "--k",
        help='size drop set',
        type=int,
        default=5
    )
    parser.add_argument(
        "--mechanism",
        help="Dynamic incentive mechanism to run; defaults to method when omitted",
        type=str,
        default=None
    )
    parser.add_argument(
        "--incentive_alpha",
        help="data contribution reward coefficient alpha",
        type=float,
        default=1.0
    )
    parser.add_argument(
        "--incentive_beta",
        help="dynamic carbon penalty coefficient beta",
        type=float,
        default=0.5
    )
    parser.add_argument(
        "--incentive_gamma",
        help="deprecated compatibility parameter; DICFL fairness is queue-based and this value is ignored",
        type=float,
        default=0.0
    )
    parser.add_argument(
        "--round_budget",
        help="per-round payment budget",
        type=float,
        default=100.0
    )
    parser.add_argument(
        "--total_budget",
        help="total payment budget",
        type=float,
        default=10000.0
    )
    parser.add_argument(
        "--payment_base",
        help="fixed participation subsidy",
        type=float,
        default=0.0
    )
    parser.add_argument(
        "--fixed_participation_cost",
        help="client fixed participation cost F_i used by utility and IR filtering",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--privacy_opportunity_cost",
        help="client privacy/opportunity cost H_i used by utility and IR filtering",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--p_min",
        help="minimum model-size/training-strength ratio",
        type=float,
        default=0.2
    )
    parser.add_argument(
        "--p_max",
        help="maximum model-size/training-strength ratio",
        type=float,
        default=1.0
    )
    parser.add_argument(
        "--carbon_mode",
        help="carbon intensity mode: periodic, uniform, or fixed",
        type=str,
        default="periodic"
    )
    parser.add_argument(
        "--cost_mode",
        help="private-cost heterogeneity mode",
        type=str,
        default="grouped"
    )
    parser.add_argument(
        "--availability_mode",
        help="availability heterogeneity mode",
        type=str,
        default="grouped"
    )
    parser.add_argument(
        "--selection_rule",
        help="client selection rule: fptas, fptas_stable, rank, or probability",
        type=str,
        default="fptas"
    )
    parser.add_argument(
        "--min_selected_clients",
        type=int,
        default=0,
        help="minimum selected clients requested by fptas_stable",
    )
    parser.add_argument(
        "--min_model_coverage",
        type=float,
        default=0.0,
        help="minimum max natural p_i requested by fptas_stable",
    )
    parser.add_argument(
        "--utility_guard",
        choices=("none", "exact_prune", "skip_round"),
        default="none",
        help="utility-safe FPTAS guard; exact_prune removes worst marginal clients before skipping",
    )
    parser.add_argument(
        "--min_round_platform_utility",
        type=float,
        default=0.0,
        help="strict lower threshold for a non-empty selected set's exact platform utility",
    )
    parser.add_argument(
        "--platform_value_max",
        help="saturating platform benefit upper bound V_max",
        type=float,
        default=100.0
    )
    parser.add_argument(
        "--saturation_xi",
        help="saturating platform benefit parameter xi",
        type=float,
        default=10.0
    )
    parser.add_argument(
        "--platform_carbon_weight",
        help="platform carbon penalty weight mu; must exceed incentive_beta",
        type=float,
        default=1.0
    )
    parser.add_argument(
        "--lyapunov_nu",
        help="drift-plus-penalty utility weight nu",
        type=float,
        default=1.0
    )
    parser.add_argument(
        "--average_budget",
        help="per-round virtual-queue budget target; non-positive derives it from total_budget/n_rounds",
        type=float,
        default=-1.0
    )
    parser.add_argument(
        "--min_participation_rate",
        help="minimum selection rate conditional on availability and IR/payment eligibility",
        type=float,
        default=0.05
    )
    parser.add_argument(
        "--fptas_epsilon",
        help="maximum multiplicative approximation error for K-item knapsack",
        type=float,
        default=0.1
    )
    parser.add_argument(
        "--fptas_additive_tolerance",
        help="uniform additive solver-error target used by adaptive FPTAS",
        type=float,
        default=10.0
    )
    parser.add_argument(
        "--fixed_fptas_epsilon",
        help="disable adaptive epsilon and use fptas_epsilon in every round",
        action="store_true"
    )
    parser.add_argument(
        "--carbon_utility_scale",
        help="scale physical carbon records to the utility units used by beta and mu",
        type=float,
        default=0.01
    )
    parser.add_argument(
        "--oort_exploration_rate",
        help="fraction of Oort selections reserved for unexplored clients",
        type=float,
        default=0.2
    )
    parser.add_argument(
        "--oort_system_penalty",
        help="Oort penalty exponent for clients exceeding preferred duration",
        type=float,
        default=2.0
    )
    parser.add_argument(
        "--oort_preferred_duration",
        help="initial Oort preferred duration; non-positive uses the client median",
        type=float,
        default=-1.0
    )
    parser.add_argument(
        "--oort_pacer_step",
        help="Oort preferred-duration increment when recent utility declines",
        type=float,
        default=0.1
    )
    parser.add_argument(
        "--oort_pacer_window",
        help="number of rounds in each Oort pacer comparison window",
        type=int,
        default=5
    )
    parser.add_argument(
        "--oort_duration_ema",
        help="EMA weight for the latest observed Oort client duration",
        type=float,
        default=0.5
    )
    parser.add_argument(
        "--cafe_utility_weight",
        help="CAFE adapted per-slot coreset utility weight",
        type=float,
        default=1.0
    )
    parser.add_argument(
        "--cafe_carbon_budget_ratio",
        help="CAFE total carbon budget as a ratio of ex-ante full-model reference carbon",
        type=float,
        default=0.7
    )
    parser.add_argument(
        "--cafe_initial_queue",
        help="initial CAFE carbon deficit queue in scaled carbon-cost units",
        type=float,
        default=0.1
    )
    parser.add_argument(
        "--ablation",
        help="ablation: none, no_carbon_penalty, no_data_reward, no_individual_rationality, no_fairness, fixed_model_size, fixed_carbon",
        type=str,
        default="none"
    )
    parser.add_argument(
        "--results_root",
        help="root path for dynamic incentive CSV results",
        type=str,
        default="experiment_results"
    )
    parser.add_argument(
        "--experiment_group",
        help="experiment batch folder under results_root; if omitted, a timestamped folder is created",
        type=str,
        default=""
    )
    parser.add_argument(
        "--experiment_name",
        help="human-readable name used when auto-generating the experiment batch folder",
        type=str,
        default=""
    )
    parser.add_argument(
        "--suite_task_id",
        help="stable task identifier assigned by the benchmark suite",
        type=str,
        default=""
    )
    parser.add_argument(
        "--target_accuracy",
        help="target accuracy used for summary carbon-to-target metrics",
        type=float,
        default=0.0
    )
    parser.add_argument(
        "--max_clients",
        help="maximum train clients to initialize; defaults to 200 for compatibility",
        type=int,
        default=200
    )
    parser.add_argument(
        "--model_size",
        help="model size used by carbon accounting",
        type=float,
        default=8.0
    )
    parser.add_argument(
        "--upload_rate",
        help="default upload rate used by carbon accounting",
        type=float,
        default=41.0
    )
    parser.add_argument(
        "--download_rate",
        help="default download rate used by carbon accounting",
        type=float,
        default=10.0
    )

    if args_list:
        args = parser.parse_args(args_list)
    else:
        args = parser.parse_args()

    return args
