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
import os
import traceback
import numpy as np
from datetime import datetime, timezone

import Carbon
from experiment_artifacts import (
    SCHEMA_VERSION,
    configuration_hash,
    fs_path,
    initialize_run_artifacts,
    json_safe,
    write_artifact_manifest,
    write_csv as write_csv_atomic,
    write_data_artifacts,
    write_json as write_json_atomic,
    write_run_status,
)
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
    client_device = "cpu" if args_.offload_client_models else args_.device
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
                device=client_device,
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
        client.dynamic_rng_seed = args_.seed * 1000003 + task_id
        client.rng.seed(client.dynamic_rng_seed)
        # here we send value k to the client, and a function attributes a random maximum capability, based on this
        # max_cap the server send a F_max subnetwork
        client.green_compute()

        clients_.append(client)

    return clients_


def _validate_client_offload(args_):
    if not args_.offload_client_models:
        return
    aggregator_type = "decentralized" if args_.decentralized else AGGREGATOR_TYPE[args_.method]
    if aggregator_type != "fjord":
        raise ValueError(
            "--offload_client_models is supported only by Fjord-based experiment methods"
        )
    if args_.n_learners != 1:
        raise ValueError("--offload_client_models currently requires --n_learners 1")
    if args_.locally_tune_clients:
        raise ValueError(
            "--offload_client_models cannot be combined with --locally_tune_clients"
        )
    if not str(args_.device).startswith("cuda"):
        raise ValueError("--offload_client_models requires a CUDA server device")


def _print_client_storage_estimate(clients, test_clients):
    all_clients = list(clients) + list(test_clients)
    if not all_clients:
        return
    first_model = all_clients[0].learners_ensemble[0].model
    model_bytes = sum(
        tensor.numel() * tensor.element_size()
        for tensor in first_model.state_dict().values()
    )
    total_gib = model_bytes * len(all_clients) / (1024 ** 3)
    print(
        "Client-model offload enabled: "
        f"{len(clients)} train + {len(test_clients)} test clients, "
        f"about {model_bytes / (1024 ** 2):.1f} MiB per model and "
        f"{total_gib:.1f} GiB CPU model storage."
    )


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
        oort_exploration_rate=args_.oort_exploration_rate,
        oort_system_penalty=args_.oort_system_penalty,
        oort_preferred_duration=args_.oort_preferred_duration,
        oort_pacer_step=args_.oort_pacer_step,
        oort_pacer_window=args_.oort_pacer_window,
        oort_duration_ema=args_.oort_duration_ema,
        cafe_utility_weight=args_.cafe_utility_weight,
        cafe_carbon_budget_ratio=args_.cafe_carbon_budget_ratio,
        cafe_initial_queue=args_.cafe_initial_queue,
        min_selected_clients=args_.min_selected_clients,
        min_model_coverage=args_.min_model_coverage,
        utility_guard=args_.utility_guard,
        min_round_platform_utility=args_.min_round_platform_utility,
        lr_schedule_clock=args_.lr_schedule_clock,
        fixed_participation_cost=args_.fixed_participation_cost,
        privacy_opportunity_cost=args_.privacy_opportunity_cost,
        offload_client_models=args_.offload_client_models,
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
    client_labels = [_labels_from_dataset(client.train_iterator.dataset) for client in clients]
    entropies = [_label_entropy(client.train_iterator.dataset) for client in clients]
    normalized_samples = _normalize(sample_counts)
    normalized_entropies = _normalize(entropies)
    observed_labels = sorted({
        label.item() if hasattr(label, "item") else label
        for labels in client_labels
        for label in labels
    })
    label_to_index = {label: index for index, label in enumerate(observed_labels)}
    median_samples = max(float(np.median(sample_counts)), 1.0)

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
            fixed_participation_cost=config.fixed_participation_cost,
            privacy_opportunity_cost=config.privacy_opportunity_cost,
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
        signature = np.zeros(max(len(observed_labels), 1), dtype=float)
        for label in client_labels[idx]:
            key = label.item() if hasattr(label, "item") else label
            signature[label_to_index[key]] += 1.0
        if signature.sum() > 0:
            signature /= signature.sum()
        client.data_signature = signature.tolist()
        compute_factor = max(float(sample_counts[idx]) / median_samples, 0.1)
        communication_factor = 0.5 * (
            41.0 / max(client.upload_rate, 1e-12)
            + 10.0 / max(client.download_rate, 1e-12)
        )
        client.oort_estimated_duration = compute_factor + communication_factor
        client.oort_statistical_utility = 0.0
        client.oort_last_selected_round = 0
        client.oort_explored = False


def _array_fingerprint(values):
    array = np.ascontiguousarray(np.asarray(values))
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode("utf-8"))
    digest.update(str(array.dtype).encode("utf-8"))
    if array.dtype.hasobject:
        digest.update(json.dumps(array.tolist(), ensure_ascii=True).encode("utf-8"))
    else:
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _class_distribution(labels):
    labels = np.asarray(labels).reshape(-1)
    if labels.size == 0:
        return {}
    values, counts = np.unique(labels, return_counts=True)
    return {
        str(value.item() if isinstance(value, np.generic) else value): int(count)
        for value, count in zip(values, counts)
    }


def _resolve_evaluation_protocol(clients, test_clients):
    if test_clients:
        empty_test_clients = [
            client.clientID for client in test_clients if client.n_test_samples <= 0
        ]
        if empty_test_clients:
            raise ValueError(
                "independent test clients must all contain test samples; "
                f"empty client ids: {empty_test_clients[:10]}"
            )
        return "independent_test_clients"

    if not clients:
        raise ValueError("evaluation requires at least one training or test client")

    empty_holdouts = [client.clientID for client in clients if client.n_test_samples <= 0]
    if empty_holdouts:
        raise ValueError(
            "no independent test clients were found and every training client must "
            "contain a non-empty local holdout test split; "
            f"empty client ids: {empty_holdouts[:10]}"
        )
    return "train_client_holdout"


def _build_data_artifacts(
        args_, config, clients, test_clients, data_dir, evaluation_protocol
):
    partition_rows = []
    for client in clients:
        train_dataset = client.train_iterator.dataset
        test_dataset = client.test_iterator.dataset
        train_labels = _labels_from_dataset(train_dataset)
        test_labels = _labels_from_dataset(test_dataset)
        partition_rows.append({
            "client_id": client.clientID,
            "train_samples": client.n_train_samples,
            "test_samples": client.n_test_samples,
            "train_class_distribution": json.dumps(
                _class_distribution(train_labels), sort_keys=True, ensure_ascii=False
            ),
            "test_class_distribution": json.dumps(
                _class_distribution(test_labels), sort_keys=True, ensure_ascii=False
            ),
            "train_label_fingerprint_sha256": _array_fingerprint(train_labels),
            "test_label_fingerprint_sha256": _array_fingerprint(test_labels),
            "client_rng_seed": getattr(client, "dynamic_rng_seed", None),
            "data_value": client.data_value,
            "private_cost": client.private_cost,
            "fixed_participation_cost": client.fixed_participation_cost,
            "privacy_opportunity_cost": client.privacy_opportunity_cost,
            "carbon_group": client.carbon_group,
            "base_carbon_intensity": client.base_carbon_intensity,
            "online_probability": client.online_probability,
            "upload_rate": client.upload_rate,
            "download_rate": client.download_rate,
        })

    canonical_rows = json.dumps(
        json_safe(partition_rows), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "dataset": args_.experiment,
        "seed": args_.seed,
        "data_root": os.path.abspath(data_dir),
        "train_root": os.path.abspath(os.path.join(data_dir, "train")),
        "test_root": os.path.abspath(os.path.join(data_dir, "test")),
        "train_client_count": len(clients),
        "test_client_count": len(test_clients),
        "evaluation_protocol": evaluation_protocol,
        "evaluation_client_count": (
            len(test_clients)
            if evaluation_protocol == "independent_test_clients"
            else len(clients)
        ),
        "evaluation_sample_count": sum(
            client.n_test_samples
            for client in (
                test_clients
                if evaluation_protocol == "independent_test_clients"
                else clients
            )
        ),
        "evaluation_metric_semantics": (
            "accuracy and loss are evaluated on independent test clients"
            if evaluation_protocol == "independent_test_clients"
            else "accuracy and loss are evaluated on each training client's local holdout test split"
        ),
        "partition_fingerprint_sha256": hashlib.sha256(
            canonical_rows.encode("utf-8")
        ).hexdigest(),
        "partition_fingerprint_scope": (
            "ordered client ids, sample counts, label arrays, and configured dynamic profiles"
        ),
        "client_directory_order": "lexicographic",
        "dynamic_state_generation": {
            "carbon_mode": config.carbon_mode,
            "availability_mode": config.availability_mode,
            "profile_seed": args_.seed,
            "client_rng_seed_formula": "seed * 1000003 + zero_based_client_index",
            "realized_states_table": "client_rounds.csv",
        },
    }
    return manifest, partition_rows


def _write_csv(path, fieldnames, rows):
    write_csv_atomic(path, fieldnames, rows)


def _append_csv(path, fieldnames, row):
    os.makedirs(fs_path(os.path.dirname(path)), exist_ok=True)
    write_header = not os.path.exists(fs_path(path))
    if not write_header:
        with open(fs_path(path), "r", newline="", encoding="utf-8") as existing_file:
            existing_fields = next(csv.reader(existing_file), [])
        if existing_fields != list(fieldnames):
            raise RuntimeError(
                f"CSV schema mismatch for {path}; start a new experiment group instead of mixing schemas."
            )
    with open(fs_path(path), "a", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(row)
        csvfile.flush()
        os.fsync(csvfile.fileno())


def _append_csv_rows(path, fieldnames, rows):
    if not rows:
        return
    os.makedirs(fs_path(os.path.dirname(path)), exist_ok=True)
    write_header = not os.path.exists(fs_path(path))
    with open(fs_path(path), "a", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
        csvfile.flush()
        os.fsync(csvfile.fileno())


def _safe_path_token(value):
    token = str(value)
    for char in ['/', '\\', ':', '*', '?', '"', '<', '>', '|', ' ']:
        token = token.replace(char, "_")
    return token


def _base_result_id(args_, config, launched_at=None):
    launched_at = launched_at or datetime.now(timezone.utc)
    timestamp = launched_at.strftime("%Y%m%dT%H%M%SZ")
    return f"r_{timestamp}_{configuration_hash(args_, config)[:8]}"


def _reserve_result_dir(parent_dir, result_name):
    os.makedirs(fs_path(parent_dir), exist_ok=True)
    candidate = os.path.join(parent_dir, result_name)
    if not os.path.exists(fs_path(candidate)):
        os.makedirs(fs_path(candidate))
        return candidate

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    for repeat_idx in range(1, 1000):
        repeated = os.path.join(parent_dir, f"{result_name}_repeat{repeat_idx:03d}_{timestamp}")
        if not os.path.exists(fs_path(repeated)):
            os.makedirs(fs_path(repeated))
            return repeated

    raise RuntimeError("Unable to reserve a non-overwriting result directory.")


def _base_experiment_group(args_, config):
    experiment_name = getattr(args_, "experiment_name", "")
    if experiment_name:
        return _safe_path_token(experiment_name)
    return "_".join(_safe_path_token(part) for part in [args_.experiment, config.mechanism])


def _experiment_group_dir(args_, config):
    group = getattr(args_, "experiment_group", "")
    if group == ".":
        group_dir = os.path.abspath(args_.results_root)
        group = os.path.basename(os.path.normpath(group_dir))
        os.makedirs(fs_path(group_dir), exist_ok=True)
        return _safe_path_token(group), group_dir
    if not group:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        group = f"{timestamp}_{_base_experiment_group(args_, config)}"
    group = _safe_path_token(group)
    group_dir = os.path.abspath(os.path.join(args_.results_root, group))
    os.makedirs(fs_path(group_dir), exist_ok=True)
    return group, group_dir


def _single_run_parent_dir(group_dir, args_, config):
    return os.path.join(
        group_dir,
        _safe_path_token(args_.experiment),
        _safe_path_token(f"seed{args_.seed}"),
        _safe_path_token(config.mechanism),
    )


def _experiment_metadata(
        args_, config, result_id="", result_dir="", run_key="", config_hash=""
):
    experiment_group = getattr(args_, "experiment_group", "")
    return {
        "schema_version": SCHEMA_VERSION,
        "experiment_group": experiment_group,
        "suite_task_id": getattr(args_, "suite_task_id", ""),
        "run_id": result_id,
        "result_id": result_id,
        "run_key": run_key,
        "config_hash": config_hash,
        "result_dir": result_dir,
        "method": args_.method,
        "mechanism": config.mechanism,
        "dataset": args_.experiment,
        "evaluation_protocol": getattr(args_, "evaluation_protocol", ""),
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
        "fixed_participation_cost": config.fixed_participation_cost,
        "privacy_opportunity_cost": config.privacy_opportunity_cost,
        "fptas_epsilon": config.fptas_epsilon,
        "fptas_additive_tolerance": config.fptas_additive_tolerance,
        "adaptive_fptas": int(config.adaptive_fptas),
        "carbon_utility_scale": config.carbon_utility_scale,
        "baseline_variant": config.baseline_variant,
        "oort_exploration_rate": config.oort_exploration_rate,
        "oort_system_penalty": config.oort_system_penalty,
        "oort_preferred_duration": config.oort_preferred_duration,
        "oort_pacer_step": config.oort_pacer_step,
        "oort_pacer_window": config.oort_pacer_window,
        "oort_duration_ema": config.oort_duration_ema,
        "cafe_utility_weight": config.cafe_utility_weight,
        "cafe_carbon_budget_ratio": config.cafe_carbon_budget_ratio,
        "cafe_initial_queue": config.cafe_initial_queue,
        "min_selected_clients": config.min_selected_clients,
        "min_model_coverage": config.min_model_coverage,
        "utility_guard": config.utility_guard,
        "min_round_platform_utility": config.min_round_platform_utility,
        "lr_schedule_clock": config.lr_schedule_clock,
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
    eligibility_by_client = {}
    selection_by_client = {}
    for row in client_rows:
        client_id = row.get("client_id")
        availability_by_client[client_id] = availability_by_client.get(client_id, 0) + int(row.get("available", 0))
        eligibility_by_client[client_id] = eligibility_by_client.get(client_id, 0) + int(row.get("eligible", 0))
        selection_by_client[client_id] = selection_by_client.get(client_id, 0) + int(row.get("selected", 0))
    availability_conditioned_rates = [
        selection_by_client.get(client_id, 0) / available
        for client_id, available in availability_by_client.items()
        if available > 0
    ]
    eligibility_conditioned_rates = [
        selection_by_client.get(client_id, 0) / eligible
        for client_id, eligible in eligibility_by_client.items()
        if eligible > 0
    ]
    round_selected_counts = [int(row.get("selected_clients", 0)) for row in global_rows]
    round_max_selected_p = [float(row.get("max_selected_p", 0.0)) for row in global_rows]
    accuracies = [float(row.get("accuracy", 0.0)) for row in global_rows]
    accuracy_drops = [max(0.0, before - after) for before, after in zip(accuracies, accuracies[1:])]
    result_id = final.get("result_id", "")
    result_dir = final.get("result_dir", "")
    summary = _experiment_metadata(
        args_,
        config,
        result_id=result_id,
        result_dir=result_dir,
        run_key=final.get("run_key", ""),
        config_hash=final.get("config_hash", ""),
    )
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
        "min_eligibility_conditioned_rate": min(eligibility_conditioned_rates or [0.0]),
        "final_budget_queue": final.get("budget_queue", 0.0),
        "final_mean_participation_queue": final.get("mean_participation_queue", 0.0),
        "final_cafe_carbon_queue": final.get("cafe_carbon_queue", 0.0),
        "cafe_effective_carbon_budget": final.get("cafe_effective_carbon_budget", 0.0),
        "cafe_effective_carbon_cost_budget": final.get("cafe_effective_carbon_cost_budget", 0.0),
        "final_oort_preferred_duration": final.get("oort_preferred_duration_current", 0.0),
        "empty_rounds": sum(count == 0 for count in round_selected_counts),
        "stability_shortfall_rounds": sum(
            not bool(int(row.get("stability_constraints_met", 1))) for row in global_rows
        ),
        "utility_guard_activation_rounds": sum(
            bool(int(row.get("utility_guard_activated", 0))) for row in global_rows
        ),
        "utility_guard_postcheck_rounds": sum(
            bool(int(row.get("utility_guard_postcheck_activated", 0))) for row in global_rows
        ),
        "utility_guard_skip_rounds": sum(
            bool(str(row.get("utility_guard_skip_reason", ""))) for row in global_rows
        ),
        "min_round_platform_utility_observed": min(
            [float(row.get("platform_utility", 0.0)) for row in global_rows] or [0.0]
        ),
        "cumulative_utility_decrease_rounds": sum(
            float(row.get("platform_utility", 0.0)) < -config.epsilon
            for row in global_rows
        ),
        "fairness_shortfall_rounds": sum(
            float(row.get("fairness_shortfall_total", 0.0)) > config.epsilon
            for row in global_rows
        ),
        "max_fairness_shortfall_total": max(
            [float(row.get("fairness_shortfall_total", 0.0)) for row in global_rows]
            or [0.0]
        ),
        "min_selected_count": min(round_selected_counts or [0]),
        "mean_selected_count": float(np.mean(round_selected_counts or [0])),
        "min_max_selected_p": min(round_max_selected_p or [0.0]),
        "mean_max_selected_p": float(np.mean(round_max_selected_p or [0.0])),
        "max_single_round_accuracy_drop": max(accuracy_drops or [0.0]),
        "target_accuracy": args_.target_accuracy,
        "target_round": target_round,
        "target_carbon": target_carbon,
    })
    return summary


def _result_fieldnames():
    metadata_fields = [
        "schema_version", "experiment_group", "suite_task_id", "run_id", "result_id",
        "run_key", "config_hash", "result_dir", "method", "mechanism", "dataset",
        "evaluation_protocol", "seed", "alpha", "beta", "gamma", "round_budget", "total_budget",
        "sampling_rate", "ablation", "carbon_mode", "cost_mode", "availability_mode",
        "selection_rule", "platform_value_max", "saturation_xi", "platform_carbon_weight",
        "lyapunov_nu", "average_budget", "min_participation_rate", "fptas_epsilon",
        "fptas_additive_tolerance", "adaptive_fptas", "carbon_utility_scale",
        "baseline_variant", "oort_exploration_rate", "oort_system_penalty",
        "oort_preferred_duration", "oort_pacer_step", "oort_pacer_window",
        "oort_duration_ema", "cafe_utility_weight", "cafe_carbon_budget_ratio",
        "cafe_initial_queue", "min_selected_clients", "min_model_coverage",
        "utility_guard", "min_round_platform_utility",
        "lr_schedule_clock", "fixed_participation_cost", "privacy_opportunity_cost",
    ]
    global_fields = [
        "round", *metadata_fields, "accuracy", "loss", "train_accuracy", "train_loss",
        "test_accuracy", "test_loss", "total_carbon", "computation_carbon",
        "communication_carbon", "carbon_cost", "model_benefit", "round_contribution",
        "cumulative_contribution_before", "cumulative_contribution", "round_payment",
        "total_payment", "cumulative_payment_before", "cumulative_payment", "platform_utility",
        "social_welfare", "budget_used", "participation_gini", "budget_queue_before",
        "budget_queue_after", "budget_queue", "mean_participation_queue_before",
        "mean_participation_queue_after", "mean_participation_queue", "round_fptas_epsilon",
        "fairness_shortfall_clients", "fairness_shortfall_total", "fairness_shortfall_reason",
        "fptas_kappa", "scaled_selection_objective", "selection_objective",
        "core_selection_objective", "realized_selection_objective",
        "selection_candidates", "available_clients", "eligible_clients", "feasible_clients",
        "selection_capacity", "effective_round_budget", "solver_payment", "selected_clients",
        "utility_safe_candidates", "utility_guard_rejected_candidates",
        "safe_delta_upper_bound", "safe_marginal_weight", "pre_guard_selected_clients",
        "post_guard_selected_clients", "predicted_exact_utility_pre_guard",
        "predicted_exact_utility", "utility_guard_activated",
        "utility_guard_postcheck_activated", "utility_guard_skip_reason",
        "core_selected_clients", "stability_fill_clients", "coverage_anchor_client_id",
        "max_selected_p", "actual_parameter_coverage", "stability_constraints_met",
        "stability_shortfall", "learning_rate",
        "cafe_carbon_queue_before", "cafe_carbon_queue_after", "cafe_carbon_queue",
        "cafe_average_carbon_cost", "cafe_effective_carbon_budget",
        "cafe_effective_carbon_cost_budget",
        "oort_preferred_duration_current",
    ]
    client_fields = [
        "round", *metadata_fields, "client_id", "selected", "available", "selection_outcome",
        "group", "d_i", "g_i", "theta_i", "a_i", "F_i", "H_i", "c_i", "p_i", "candidate_payment", "candidate_utility",
        "candidate_contribution", "candidate_carbon", "candidate_communication_carbon",
        "candidate_computation_carbon", "candidate_carbon_cost", "candidate_private_cost",
        "payment", "utility", "carbon", "communication_carbon", "computation_carbon",
        "carbon_cost", "green_score", "fairness_bonus", "marginal_weight",
        "safe_marginal_weight", "utility_safe_value", "utility_safe_eligible",
        "removed_by_utility_guard",
        "linearized_value", "drift_value", "drift_value_positive", "ir_feasible",
        "budget_feasible", "positive_objective", "solver_feasible",
        "selection_policy", "selection_score", "payment_applicable",
        "statistical_utility", "estimated_duration", "exploration_bonus",
        "oort_explored", "cafe_marginal_value", "carbon_budget_feasible",
        "participation_queue_before", "participation_queue_after", "participation_queue",
        "eligible", "availability_count", "availability_conditioned_rate",
        "eligibility_count", "eligibility_conditioned_rate", "selected_count_before",
        "selected_count_after", "selected_count", "selected_by_core_fptas",
        "selected_by_stability_fill", "coverage_anchor",
    ]
    summary_fields = [
        *metadata_fields, "final_accuracy", "final_loss", "total_carbon",
        "carbon_per_accuracy", "total_payment", "mean_client_utility", "platform_utility",
        "social_welfare", "participation_gini", "min_group_participation",
        "min_availability_conditioned_rate", "min_eligibility_conditioned_rate", "final_budget_queue",
        "final_mean_participation_queue", "final_cafe_carbon_queue",
        "cafe_effective_carbon_budget", "cafe_effective_carbon_cost_budget",
        "final_oort_preferred_duration", "empty_rounds", "stability_shortfall_rounds",
        "utility_guard_activation_rounds", "utility_guard_postcheck_rounds",
        "utility_guard_skip_rounds", "min_round_platform_utility_observed",
        "cumulative_utility_decrease_rounds",
        "fairness_shortfall_rounds", "max_fairness_shortfall_total",
        "min_selected_count", "mean_selected_count", "min_max_selected_p",
        "mean_max_selected_p", "max_single_round_accuracy_drop",
        "target_accuracy", "target_round", "target_carbon",
    ]
    return global_fields, client_fields, summary_fields


def _run_experiment_body(
        args_, incentive_config, experiment_group, group_dir, result_dir, result_id,
        run_key, config_hash,
):
    data_dir = get_data_dir(args_.experiment)
    if "logs_root" in args_:
        logs_root = os.path.join(os.path.abspath(args_.logs_root), result_id)
    else:
        logs_root = os.path.join(result_dir, "tensorboard")

    print("==> Clients initialization..")
    clients = init_clients(
        args_,
        root_path=os.path.join(data_dir, "train"),
        logs_root=os.path.join(logs_root, "train"),
    )
    configure_clients_for_incentives(clients, incentive_config, args_.seed)

    print("==> Test Clients initialization..")
    test_clients = init_clients(
        args_,
        root_path=os.path.join(data_dir, "test"),
        logs_root=os.path.join(logs_root, "test"),
    )
    if args_.offload_client_models:
        _print_client_storage_estimate(clients, test_clients)
    evaluation_protocol = _resolve_evaluation_protocol(clients, test_clients)
    args_.evaluation_protocol = evaluation_protocol
    data_manifest, partition_rows = _build_data_artifacts(
        args_, incentive_config, clients, test_clients, data_dir, evaluation_protocol
    )
    write_data_artifacts(result_dir, data_manifest, partition_rows)

    logs_path = os.path.join(logs_root, "train", "global")
    os.makedirs(logs_path, exist_ok=True)
    global_train_logger = SummaryWriter(logs_path)

    logs_path = os.path.join(logs_root, "test", "global")
    os.makedirs(logs_path, exist_ok=True)
    global_test_logger = SummaryWriter(logs_path)

    global_learners_ensemble = get_learners_ensemble(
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
        mu=args_.mu,
    )

    aggregator_type = "decentralized" if args_.decentralized else AGGREGATOR_TYPE[args_.method]
    aggregator = get_aggregator(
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
        incentive_config=incentive_config,
    )

    global_fields, client_fields, summary_fields = _result_fieldnames()
    global_path = os.path.join(result_dir, "global_rounds.csv")
    client_path = os.path.join(result_dir, "client_rounds.csv")
    _write_csv(global_path, global_fields, [])
    _write_csv(client_path, client_fields, [])

    tr_acc, tr_round, test_acc, test_round, carbon_emitted = [], [], [], [], []
    global_rows, client_rows = [], []
    print("Training..")
    pbar = tqdm(total=args_.n_rounds)
    last_accuracy = 0.0
    last_loss = 0.0
    last_train_accuracy = 0.0
    last_train_loss = 0.0
    metadata = _experiment_metadata(
        args_, incentive_config, result_id, result_dir, run_key, config_hash
    )

    try:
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
            round_record.update(metadata)
            round_record.update({
                "accuracy": last_accuracy,
                "loss": last_loss,
                "train_accuracy": last_train_accuracy,
                "train_loss": last_train_loss,
                "test_accuracy": last_accuracy,
                "test_loss": last_loss,
            })
            round_client_rows = []
            for row in aggregator.round_client_records:
                client_row = dict(row)
                client_row.update(metadata)
                round_client_rows.append(client_row)

            global_rows.append(round_record)
            client_rows.extend(round_client_rows)
            _append_csv_rows(global_path, global_fields, [round_record])
            _append_csv_rows(client_path, client_fields, round_client_rows)
            write_run_status(
                result_dir,
                "running",
                last_completed_round=round_record["round"],
                global_row_count=len(global_rows),
                client_row_count=len(client_rows),
            )
            carbon_emitted.append(round_record.get("total_carbon", 0.0))
            pbar.update(1)
    finally:
        pbar.close()

    if "save_path" in args_:
        save_root = os.path.join(os.path.abspath(args_.save_path), result_id)
        os.makedirs(fs_path(save_root), exist_ok=True)
        aggregator.save_state(save_root)

    summary = _summarize_run(args_, incentive_config, global_rows, client_rows, clients)
    _write_csv(os.path.join(result_dir, "summary.csv"), summary_fields, [summary])
    write_json_atomic(
        os.path.join(result_dir, "metrics.json"),
        {
            "schema_version": SCHEMA_VERSION,
            "run_id": result_id,
            "run_key": run_key,
            "canonical_artifacts": {
                "global_rounds": "global_rounds.csv",
                "client_rounds": "client_rounds.csv",
                "summary": "summary.csv",
                "configuration": "run_config.json",
            },
            "summary": summary,
        },
    )
    return tr_acc, tr_round, test_acc, test_round, carbon_emitted


def _append_run_index(group_dir, args_, config, run_info):
    index_fields = [
        "schema_version", "experiment_group", "suite_task_id", "dataset", "seed",
        "mechanism", "method", "run_id", "result_id", "run_key", "config_hash",
        "status", "result_dir", "global_rounds_csv", "client_rounds_csv", "summary_csv",
        "run_config_json", "run_status_json", "metrics_json", "artifact_manifest_csv",
    ]
    result_dir = run_info["result_dir"]
    _append_csv(
        os.path.join(group_dir, "index.csv"),
        index_fields,
        {
            "schema_version": SCHEMA_VERSION,
            "experiment_group": run_info["experiment_group"],
            "suite_task_id": getattr(args_, "suite_task_id", ""),
            "dataset": args_.experiment,
            "seed": args_.seed,
            "mechanism": config.mechanism,
            "method": args_.method,
            "run_id": run_info["run_id"],
            "result_id": run_info["run_id"],
            "run_key": run_info["run_key"],
            "config_hash": run_info["config_hash"],
            "status": "completed",
            "result_dir": result_dir,
            "global_rounds_csv": os.path.join(result_dir, "global_rounds.csv"),
            "client_rounds_csv": os.path.join(result_dir, "client_rounds.csv"),
            "summary_csv": os.path.join(result_dir, "summary.csv"),
            "run_config_json": os.path.join(result_dir, "run_config.json"),
            "run_status_json": os.path.join(result_dir, "run_status.json"),
            "metrics_json": os.path.join(result_dir, "metrics.json"),
            "artifact_manifest_csv": os.path.join(result_dir, "artifact_manifest.csv"),
        },
    )


def _update_standalone_manifest(group_dir, args_, config, run_info, status, error=None):
    manifest_path = os.path.join(group_dir, "manifest.json")
    if os.path.isfile(fs_path(manifest_path)):
        with open(fs_path(manifest_path), "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        if manifest.get("package_type") not in {None, "standalone_runs"}:
            raise RuntimeError(
                "Cannot append an unregistered standalone run to a benchmark-suite package."
            )
    else:
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "package_type": "standalone_runs",
            "experiment_group": run_info["experiment_group"],
            "experiment_group_dir": group_dir,
            "created_at_utc": run_info["started_at_utc"],
            "runs": [],
        }

    task = next(
        (
            row for row in manifest["runs"]
            if row.get("task_id") == run_info["suite_task_id"]
        ),
        None,
    )
    if task is None:
        task = {
            "task_id": run_info["suite_task_id"],
            "dataset": args_.experiment,
            "seed": args_.seed,
            "mechanism": config.mechanism,
            "run_id": run_info["run_id"],
            "run_key": run_info["run_key"],
            "config_hash": run_info["config_hash"],
            "started_at_utc": run_info["started_at_utc"],
        }
        manifest["runs"].append(task)
    task["status"] = status
    if status in {"completed", "failed"}:
        task["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    if error is not None:
        task["error"] = error

    statuses = {row.get("status") for row in manifest["runs"]}
    if "failed" in statuses:
        manifest["status"] = "failed"
    elif statuses == {"completed"}:
        manifest["status"] = "completed"
    else:
        manifest["status"] = "running"
    write_json_atomic(manifest_path, manifest)


def run_experiment(args_):
    torch.manual_seed(args_.seed)
    random.seed(args_.seed)
    np.random.seed(args_.seed)

    _validate_client_offload(args_)
    incentive_config = build_incentive_config(args_)
    experiment_group, group_dir = _experiment_group_dir(args_, incentive_config)
    args_.experiment_group = experiment_group
    launched_at = datetime.now(timezone.utc)
    config_hash = configuration_hash(args_, incentive_config)
    result_parent_dir = _single_run_parent_dir(group_dir, args_, incentive_config)
    result_id = _base_result_id(args_, incentive_config, launched_at)
    result_dir = os.path.abspath(_reserve_result_dir(result_parent_dir, result_id))
    run_key = os.path.relpath(result_dir, group_dir).replace(os.sep, "/")
    run_info = {
        "schema_version": SCHEMA_VERSION,
        "experiment_group": experiment_group,
        "suite_task_id": getattr(args_, "suite_task_id", ""),
        "run_id": os.path.basename(result_dir),
        "run_key": run_key,
        "config_hash": config_hash,
        "result_dir": result_dir,
        "group_dir": group_dir,
        "dataset": args_.experiment,
        "seed": args_.seed,
        "mechanism": incentive_config.mechanism,
        "started_at_utc": launched_at.isoformat(),
    }
    standalone_manifest = not getattr(args_, "suite_task_id", "")
    if standalone_manifest:
        args_.suite_task_id = f"single_{run_info['run_id']}"
        run_info["suite_task_id"] = args_.suite_task_id
        _update_standalone_manifest(
            group_dir, args_, incentive_config, run_info, "running"
        )

    try:
        initialize_run_artifacts(result_dir, args_, incentive_config, run_info)
        outputs = _run_experiment_body(
            args_,
            incentive_config,
            experiment_group,
            group_dir,
            result_dir,
            run_info["run_id"],
            run_key,
            config_hash,
        )
        write_run_status(
            result_dir,
            "completed",
            last_completed_round=args_.n_rounds,
        )
        write_artifact_manifest(result_dir)
        _append_run_index(group_dir, args_, incentive_config, run_info)
        if standalone_manifest:
            _update_standalone_manifest(
                group_dir, args_, incentive_config, run_info, "completed"
            )
        return outputs
    except BaseException as error:
        write_run_status(
            result_dir,
            "failed",
            error_type=type(error).__name__,
            error_message=str(error),
            traceback=traceback.format_exc(),
        )
        try:
            write_artifact_manifest(result_dir)
        except (OSError, ValueError):
            pass
        if standalone_manifest:
            try:
                _update_standalone_manifest(
                    group_dir,
                    args_,
                    incentive_config,
                    run_info,
                    "failed",
                    error=f"{type(error).__name__}: {error}",
                )
            except (OSError, ValueError, RuntimeError):
                pass
        raise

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

