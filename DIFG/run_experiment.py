"""Run Experiment

This script allows to run one federated learning experiment; the experiment name, the method and the
number of clients/tasks should be precised along side with the hyper-parameters of the experiment.

The results of the experiment (i.e., training logs) are written to ./logs/ folder.

This file can also be imported as a module and contains the following function:

    * run_experiment - runs one experiments given its arguments
"""
import random
import csv
import hashlib
import json
import numpy as np
from datetime import datetime

import Carbon
from incentive import IncentiveConfig, participation_gini
from utils.utils import *
from utils.constants import *
from utils.args import *

try:
    from tensorboardX import SummaryWriter
except ImportError:
    class SummaryWriter:
        """CSV/JSON experiments remain runnable when TensorBoard is optional."""

        def __init__(self, *args, **kwargs):
            pass

        def add_scalar(self, *args, **kwargs):
            pass


def init_clients(args_, root_path, logs_root):
    """
    initialize clients from raw_data folders
    :param args_:
    :param root_path: path to directory containing raw_data folders
    :param logs_root: path to logs root
    :return: List[Client]
    """
    print("===> Building raw_data iterators..")
    train_iterators, val_iterators, test_iterators =\
        get_loaders(
            type_=LOADER_TYPE[args_.experiment],
            root_path=root_path,
            batch_size=args_.bz,
            is_validation=args_.validation
        )

    print("===> Initializing clients..")
    clients_ = []
    for task_id, (train_iterator, val_iterator, test_iterator) in \
            enumerate(tqdm(zip(train_iterators, val_iterators, test_iterators), total=len(train_iterators))):
        if len(clients_) >= args_.max_clients:
            print(len(clients_))
            break
        if train_iterator is None or test_iterator is None:
            continue
# get client model instance 
        learners_ensemble =\
            get_learners_ensemble(
                n_learners=args_.n_learners,# we have 1 learner
                name=args_.experiment,
                device=args_.device,
                optimizer_name=args_.optimizer,
                scheduler_name=args_.lr_scheduler,
                initial_lr=args_.lr,
                input_dim=args_.input_dimension,
                output_dim=args_.output_dimension,
                n_rounds=args_.n_rounds,
                seed=args_.seed,
                mu=args_.mu
            )

        logs_path = os.path.join(logs_root, "task_{}".format(task_id))
        os.makedirs(logs_path, exist_ok=True)
        logger = SummaryWriter(logs_path)

        client = get_client(
            client_type=CLIENT_TYPE[args_.method],
            learners_ensemble=learners_ensemble,
            q=args_.q,
            train_iterator=train_iterator,
            val_iterator=val_iterator,
            test_iterator=test_iterator,
            logger=logger,
            local_steps=args_.local_steps,
            tune_locally=args_.locally_tune_clients,
            k=args_.k,
            green = 1,
            energyClient= 65,
            carbonIntensity = 0,
            clientID = task_id + 1,
            #carbonIntensity = random.choice([0.01, 0.1 , 1 , 10 , 100 ,1000]),
        )
        # here we send value k to the client, and a function attributes a random maximum capability, based on this
        # max_cap the server send a F_max subnetwork
        client.green_compute()

        clients_.append(client)

    return clients_


def _labels_from_dataset(dataset):
    if hasattr(dataset, "targets"):
        targets = dataset.targets
        if hasattr(targets, "detach"):
            targets = targets.detach().cpu().numpy()
        return np.asarray(targets).reshape(-1)
    if hasattr(dataset, "data"):
        labels = []
        for item in dataset.data:
            if isinstance(item, (list, tuple)) and len(item) > 1:
                labels.append(item[1])
        if labels:
            return np.asarray(labels).reshape(-1)
    return np.asarray([])


def _label_entropy(dataset):
    labels = _labels_from_dataset(dataset)
    if labels.size == 0:
        return 0.0
    _, counts = np.unique(labels, return_counts=True)
    probabilities = counts / counts.sum()
    entropy = -np.sum(probabilities * np.log(probabilities + 1e-12))
    return float(entropy)


def _normalize(values):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return values
    span = values.max() - values.min()
    if span <= 1e-12:
        return np.ones_like(values)
    return (values - values.min()) / (span + 1e-12)


def build_incentive_config(args_):
    mechanism = args_.mechanism or args_.method
    if mechanism == "Fjord":
        mechanism = "FjORD"
    return IncentiveConfig(
        mechanism=mechanism,
        alpha=args_.incentive_alpha,
        beta=args_.incentive_beta,
        gamma=args_.incentive_gamma,
        round_budget=args_.round_budget,
        total_budget=args_.total_budget,
        p_min=args_.p_min,
        p_max=args_.p_max,
        payment_base=args_.payment_base,
        carbon_mode=args_.carbon_mode,
        cost_mode=args_.cost_mode,
        availability_mode=args_.availability_mode,
        selection_rule=args_.selection_rule,
        ablation=args_.ablation,
        model_size=args_.model_size,
        upload_rate=args_.upload_rate,
        download_rate=args_.download_rate,
        total_rounds=args_.n_rounds,
        platform_value_max=args_.platform_value_max,
        saturation_xi=args_.saturation_xi,
        platform_carbon_weight=args_.platform_carbon_weight,
        lyapunov_nu=args_.lyapunov_nu,
        average_budget=args_.average_budget,
        min_participation_rate=args_.min_participation_rate,
        fptas_epsilon=args_.fptas_epsilon,
        fptas_additive_tolerance=args_.fptas_additive_tolerance,
        adaptive_fptas=not args_.fixed_fptas_epsilon,
        carbon_utility_scale=args_.carbon_utility_scale,
    )


def configure_clients_for_incentives(clients, config, seed):
    rng = random.Random(seed)
    carbon_profiles = [
        ("low", 0.15),
        ("middle", 0.47),
        ("high", 0.895),
    ]
    cost_profiles = [0.2, 0.6, 1.0]
    availability_profiles = [0.9, 0.6, 0.3]
    upload_profiles = [20.0, 41.0, 80.0]
    download_profiles = [5.0, 10.0, 20.0]

    sample_counts = [client.n_train_samples for client in clients]
    entropies = [_label_entropy(client.train_iterator.dataset) for client in clients]
    normalized_samples = _normalize(sample_counts)
    normalized_entropies = _normalize(entropies)

    for idx, client in enumerate(clients):
        profile_idx = idx % len(carbon_profiles)
        carbon_group, base_carbon = carbon_profiles[profile_idx]
        data_value = 0.5 + 0.5 * (
            0.6 * normalized_samples[idx] + 0.4 * normalized_entropies[idx]
        )
        if config.cost_mode == "uniform":
            private_cost = rng.uniform(0.2, 1.0)
        else:
            private_cost = cost_profiles[idx % len(cost_profiles)]
        if config.availability_mode == "uniform":
            online_probability = rng.uniform(0.3, 0.9)
        else:
            online_probability = availability_profiles[idx % len(availability_profiles)]
        client.configure_dynamic_profile(
            mechanism=config.mechanism,
            alpha=config.alpha,
            beta=config.beta,
            p_min=config.p_min,
            p_max=config.p_max,
            private_cost=private_cost,
            data_value=float(data_value),
            base_carbon_intensity=base_carbon,
            carbon_group=carbon_group,
            online_probability=online_probability,
            upload_rate=upload_profiles[idx % len(upload_profiles)],
            download_rate=download_profiles[idx % len(download_profiles)],
            no_data_reward=config.no_data_reward,
            no_carbon_penalty=config.no_carbon_penalty,
            fixed_model_size=config.fixed_model_size,
            fixed_carbon=config.fixed_carbon,
        )


def _write_csv(path, fieldnames, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _append_csv(path, fieldnames, row):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_header = not os.path.exists(path)
    with open(path, "a", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "__dict__"):
        return _json_safe(vars(value))
    return value


def _write_json(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as jsonfile:
        json.dump(_json_safe(payload), jsonfile, indent=2, sort_keys=True)


def _safe_path_token(value):
    token = str(value)
    for char in ['/', '\\', ':', '*', '?', '"', '<', '>', '|', ' ']:
        token = token.replace(char, "_")
    return token


def _base_result_id(args_, config):
    parts = [
        args_.experiment,
        args_.method,
        config.mechanism,
        f"seed{args_.seed}",
        f"a{config.alpha}",
        f"b{config.beta}",
        f"g{config.gamma}",
        f"budget{config.round_budget}",
        f"sr{args_.sampling_rate}",
        config.ablation,
        config.carbon_mode,
        config.cost_mode,
        config.availability_mode,
        config.selection_rule,
    ]
    return "_".join(_safe_path_token(part) for part in parts)


def _reserve_result_dir(parent_dir, result_name):
    os.makedirs(parent_dir, exist_ok=True)
    candidate = os.path.join(parent_dir, result_name)
    if not os.path.exists(candidate):
        os.makedirs(candidate)
        return candidate

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    for repeat_idx in range(1, 1000):
        repeated = os.path.join(parent_dir, f"{result_name}_repeat{repeat_idx:03d}_{timestamp}")
        if not os.path.exists(repeated):
            os.makedirs(repeated)
            return repeated

    raise RuntimeError("Unable to reserve a non-overwriting result directory.")


def _compact_result_id(result_id, max_length=96):
    if len(result_id) <= max_length:
        return result_id
    digest = hashlib.md5(result_id.encode("utf-8")).hexdigest()[:10]
    prefix = result_id[:max_length - len(digest) - 1].rstrip("_-.")
    return f"{prefix}_{digest}"


def _base_experiment_group(args_, config):
    experiment_name = getattr(args_, "experiment_name", "")
    if experiment_name:
        return _safe_path_token(experiment_name)
    return "_".join(_safe_path_token(part) for part in [args_.experiment, config.mechanism])


def _experiment_group_dir(args_, config):
    group = getattr(args_, "experiment_group", "")
    if group == ".":
        group_dir = args_.results_root
        group = os.path.basename(os.path.normpath(group_dir))
        os.makedirs(group_dir, exist_ok=True)
        return _safe_path_token(group), group_dir
    if not group:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        group = f"{timestamp}_{_base_experiment_group(args_, config)}"
    group = _safe_path_token(group)
    group_dir = os.path.join(args_.results_root, group)
    os.makedirs(group_dir, exist_ok=True)
    return group, group_dir


def _single_run_parent_dir(group_dir, args_):
    return os.path.join(
        group_dir,
        _safe_path_token(args_.experiment),
        _safe_path_token(f"seed{args_.seed}")
    )


def _experiment_metadata(args_, config, result_id="", result_dir=""):
    experiment_group = getattr(args_, "experiment_group", "")
    return {
        "experiment_group": experiment_group,
        "result_id": result_id,
        "result_dir": result_dir,
        "method": args_.method,
        "mechanism": config.mechanism,
        "dataset": args_.experiment,
        "seed": args_.seed,
        "alpha": config.alpha,
        "beta": config.beta,
        "gamma": config.gamma,
        "round_budget": config.round_budget,
        "total_budget": config.total_budget,
        "sampling_rate": args_.sampling_rate,
        "ablation": config.ablation,
        "carbon_mode": config.carbon_mode,
        "cost_mode": config.cost_mode,
        "availability_mode": config.availability_mode,
        "selection_rule": config.selection_rule,
        "platform_value_max": config.platform_value_max,
        "saturation_xi": config.saturation_xi,
        "platform_carbon_weight": config.platform_carbon_weight,
        "lyapunov_nu": config.lyapunov_nu,
        "average_budget": config.average_budget_target,
        "min_participation_rate": config.min_participation_rate,
        "fptas_epsilon": config.fptas_epsilon,
        "fptas_additive_tolerance": config.fptas_additive_tolerance,
        "adaptive_fptas": int(config.adaptive_fptas),
        "carbon_utility_scale": config.carbon_utility_scale,
    }


def _summarize_run(args_, config, global_rows, client_rows, clients):
    if not global_rows:
        return {}
    final = global_rows[-1]
    final_accuracy = final.get("accuracy", 0.0)
    total_carbon = sum(row.get("total_carbon", 0.0) for row in global_rows)
    total_payment = sum(row.get("total_payment", 0.0) for row in global_rows)
    target_round = ""
    target_carbon = ""
    if args_.target_accuracy > 0:
        cumulative_carbon = 0.0
        for row in global_rows:
            cumulative_carbon += row.get("total_carbon", 0.0)
            if row.get("accuracy", 0.0) >= args_.target_accuracy:
                target_round = row["round"]
                target_carbon = cumulative_carbon
                break
    selected_counts = [client.selected_count for client in clients]
    group_counts = {}
    for client in clients:
        group_counts.setdefault(client.carbon_group, []).append(client.selected_count)
    min_group_participation = min(
        [min(values) for values in group_counts.values() if values] or [0]
    )
    availability_by_client = {}
    selection_by_client = {}
    for row in client_rows:
        client_id = row.get("client_id")
        availability_by_client[client_id] = availability_by_client.get(client_id, 0) + int(row.get("available", 0))
        selection_by_client[client_id] = selection_by_client.get(client_id, 0) + int(row.get("selected", 0))
    availability_conditioned_rates = [
        selection_by_client.get(client_id, 0) / available
        for client_id, available in availability_by_client.items()
        if available > 0
    ]
    result_id = final.get("result_id", "")
    result_dir = final.get("result_dir", "")
    summary = _experiment_metadata(args_, config, result_id=result_id, result_dir=result_dir)
    summary.update({
        "final_accuracy": final_accuracy,
        "final_loss": final.get("loss", 0.0),
        "total_carbon": total_carbon,
        "carbon_per_accuracy": total_carbon / max(final_accuracy, 1e-12),
        "total_payment": total_payment,
        "mean_client_utility": np.mean([client.total_utility for client in clients]) if clients else 0.0,
        "platform_utility": sum(row.get("platform_utility", 0.0) for row in global_rows),
        "social_welfare": sum(row.get("social_welfare", 0.0) for row in global_rows),
        "participation_gini": participation_gini(selected_counts),
        "min_group_participation": min_group_participation,
        "min_availability_conditioned_rate": min(availability_conditioned_rates or [0.0]),
        "final_budget_queue": final.get("budget_queue", 0.0),
        "final_mean_participation_queue": final.get("mean_participation_queue", 0.0),
        "target_accuracy": args_.target_accuracy,
        "target_round": target_round,
        "target_carbon": target_carbon,
    })
    return summary


def run_experiment(args_):
    torch.manual_seed(args_.seed)
    random.seed(args_.seed)
    np.random.seed(args_.seed)

    data_dir = get_data_dir(args_.experiment)
    incentive_config = build_incentive_config(args_)
    experiment_group, group_dir = _experiment_group_dir(args_, incentive_config)
    args_.experiment_group = experiment_group
    result_parent_dir = _single_run_parent_dir(group_dir, args_)
    result_dir = _reserve_result_dir(result_parent_dir, _safe_path_token(incentive_config.mechanism))
    result_id = os.path.basename(result_dir)

    if "logs_root" in args_:
        logs_root = os.path.join(args_.logs_root, result_id)
    else:
        logs_root = os.path.join(result_dir, "tensorboard")

    print("==> Clients initialization..")
    clients = init_clients(
        args_,
        root_path=os.path.join(data_dir, "train"),
        logs_root=os.path.join(logs_root, "train")
    )
    configure_clients_for_incentives(clients, incentive_config, args_.seed)

    print("==> Test Clients initialization..")
    test_clients = init_clients(
        args_,
        root_path=os.path.join(data_dir, "test"),
        logs_root=os.path.join(logs_root, "test")
    )

    logs_path = os.path.join(logs_root, "train", "global")
    os.makedirs(logs_path, exist_ok=True)
    global_train_logger = SummaryWriter(logs_path)

    logs_path = os.path.join(logs_root, "test", "global")
    os.makedirs(logs_path, exist_ok=True)
    global_test_logger = SummaryWriter(logs_path)

    global_learners_ensemble = \
        get_learners_ensemble(
            n_learners=args_.n_learners,
            name=args_.experiment,
            device=args_.device,
            optimizer_name=args_.optimizer,
            scheduler_name=args_.lr_scheduler,
            initial_lr=args_.lr,
            input_dim=args_.input_dimension,
            output_dim=args_.output_dimension,
            n_rounds=args_.n_rounds,
            seed=args_.seed,
            mu=args_.mu
        )

    if args_.decentralized:
        aggregator_type = 'decentralized'
    else:
        aggregator_type = AGGREGATOR_TYPE[args_.method]

    aggregator =\
        get_aggregator(
            aggregator_type=aggregator_type,
            clients=clients,
            global_learners_ensemble=global_learners_ensemble,
            lr_lambda=args_.lr_lambda,
            lr=args_.lr,
            q=args_.q,
            mu=args_.mu,
            communication_probability=args_.communication_probability,
            sampling_rate=args_.sampling_rate,
            log_freq=args_.log_freq,
            global_train_logger=global_train_logger,
            global_test_logger=global_test_logger,
            test_clients=test_clients,
            verbose=args_.verbose,
            seed=args_.seed,
            k=args_.k,
            incentive_config=incentive_config
        )
    tr_acc, tr_round ,test_acc, test_round, carbonEmmited= [], [], [], [], []
    global_rows, client_rows = [], []
    print("Training..")
    pbar = tqdm(total=args_.n_rounds)
    last_accuracy = 0.0
    last_loss = 0.0
    last_train_accuracy = 0.0
    last_train_loss = 0.0

    for _ in range(args_.n_rounds):
        torch.cuda.empty_cache()
        tr_1, tr_2, testa, testr, _, _, _, _, _ = aggregator.mix()
        if len(testa) > 0:
            tr_acc.append(tr_1[0])
            tr_round.append(tr_2[0])
            test_acc.append(testa[0])
            test_round.append(testr[0])
            last_accuracy = aggregator.latest_test_accuracy
            last_loss = aggregator.latest_test_loss
            last_train_accuracy = aggregator.latest_train_accuracy
            last_train_loss = aggregator.latest_train_loss
        round_record = dict(aggregator.round_global_record)
        round_record.update(_experiment_metadata(args_, incentive_config, result_id=result_id, result_dir=result_dir))
        round_record.update({
            "accuracy": last_accuracy,
            "loss": last_loss,
            "train_accuracy": last_train_accuracy,
            "train_loss": last_train_loss,
            "test_accuracy": last_accuracy,
            "test_loss": last_loss,
        })
        global_rows.append(round_record)
        for row in aggregator.round_client_records:
            client_row = dict(row)
            client_row.update(_experiment_metadata(args_, incentive_config, result_id=result_id, result_dir=result_dir))
            client_rows.append(client_row)
        carbonEmmited.append(round_record.get("total_carbon", 0.0))
        pbar.update(1)
    pbar.close()

    if "save_path" in args_:
        save_root = os.path.join(args_.save_path)
        os.makedirs(save_root, exist_ok=True)
        aggregator.save_state(save_root)

    metadata_fields = [
        "experiment_group", "result_id", "result_dir", "method", "mechanism", "dataset", "seed", "alpha", "beta", "gamma", "round_budget",
        "total_budget", "sampling_rate", "ablation", "carbon_mode", "cost_mode",
        "availability_mode", "selection_rule", "platform_value_max", "saturation_xi",
        "platform_carbon_weight", "lyapunov_nu", "average_budget", "min_participation_rate",
        "fptas_epsilon", "fptas_additive_tolerance", "adaptive_fptas", "carbon_utility_scale"
    ]
    global_fields = [
        "round", *metadata_fields, "accuracy", "loss",
        "train_accuracy", "train_loss", "test_accuracy", "test_loss", "total_carbon",
        "computation_carbon", "communication_carbon", "carbon_cost", "model_benefit",
        "round_contribution", "cumulative_contribution", "total_payment", "platform_utility",
        "social_welfare", "budget_used", "participation_gini", "budget_queue",
        "mean_participation_queue", "round_fptas_epsilon", "selection_objective",
        "selection_candidates", "selected_clients"
    ]
    client_fields = [
        "round", *metadata_fields, "client_id", "selected", "available",
        "group", "d_i", "g_i", "c_i", "p_i", "payment", "utility", "carbon",
        "communication_carbon", "computation_carbon", "carbon_cost", "green_score",
        "fairness_bonus", "marginal_weight", "linearized_value", "drift_value",
        "participation_queue", "availability_conditioned_rate", "selected_count"
    ]
    summary_fields = [
        *metadata_fields, "final_accuracy", "final_loss", "total_carbon",
        "carbon_per_accuracy", "total_payment", "mean_client_utility", "platform_utility",
        "social_welfare", "participation_gini", "min_group_participation",
        "min_availability_conditioned_rate", "final_budget_queue", "final_mean_participation_queue",
        "target_accuracy", "target_round", "target_carbon"
    ]
    summary = _summarize_run(args_, incentive_config, global_rows, client_rows, clients)
    config_payload = {
        "args": vars(args_),
        "incentive_config": vars(incentive_config),
        "result": {
            "experiment_group": experiment_group,
            "result_id": result_id,
            "result_dir": result_dir,
            "group_dir": group_dir,
        },
    }
    metrics_payload = {
        "config": config_payload,
        "global_rounds": global_rows,
        "client_rounds": client_rows,
        "summary": summary,
    }

    _write_csv(os.path.join(result_dir, "metrics.csv"), global_fields, global_rows)
    _write_csv(os.path.join(result_dir, "global_rounds.csv"), global_fields, global_rows)
    _write_csv(os.path.join(result_dir, "client_rounds.csv"), client_fields, client_rows)
    _write_csv(os.path.join(result_dir, "summary.csv"), summary_fields, [summary])
    _write_json(os.path.join(result_dir, "config.json"), config_payload)
    _write_json(os.path.join(result_dir, "metrics.json"), metrics_payload)

    index_fields = [
        "experiment_group", "dataset", "seed", "mechanism", "method",
        "result_id", "result_dir", "metrics_csv", "client_rounds_csv",
        "summary_csv", "config_json", "metrics_json"
    ]
    _append_csv(
        os.path.join(group_dir, "index.csv"),
        index_fields,
        {
            "experiment_group": experiment_group,
            "dataset": args_.experiment,
            "seed": args_.seed,
            "mechanism": incentive_config.mechanism,
            "method": args_.method,
            "result_id": result_id,
            "result_dir": result_dir,
            "metrics_csv": os.path.join(result_dir, "metrics.csv"),
            "client_rounds_csv": os.path.join(result_dir, "client_rounds.csv"),
            "summary_csv": os.path.join(result_dir, "summary.csv"),
            "config_json": os.path.join(result_dir, "config.json"),
            "metrics_json": os.path.join(result_dir, "metrics.json"),
        }
    )

    return tr_acc, tr_round, test_acc, test_round, carbonEmmited

if __name__ == "__main__":
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    args = parse_args()
    tr_acc, tr_round , test_acc , test_round, carbonEmmited = run_experiment(args)

    print(tr_acc)
    print(tr_round)
    print(test_acc)
    print(test_round)
    print(carbonEmmited)

