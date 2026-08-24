"""Run all Dynamic Incentive-FedGreen baselines with matched settings.

Example:
    python run_incentive_benchmark_suite.py --datasets emnist,cifar10,cifar100,femnist --seeds 1234,2024 --n_rounds 100 --device cuda

Arguments after ``--`` are forwarded to every ``run_experiment.py`` call.
"""
import argparse
from datetime import datetime
import os
import shlex
import subprocess
import sys

from experiment_artifacts import SCHEMA_VERSION, utc_now_iso, write_json
from incentive import INCENTIVE_MECHANISMS


DEFAULT_MECHANISMS = [
    "FedAvg-Random",
    "Oort",
    "FedGreen",
    "CAFE",
    "Incentive-FedGreen",
    "Fair-Incentive-FedGreen",
]


def _csv_values(value, cast=str):
    return [cast(item.strip()) for item in value.split(",") if item.strip()]


def _safe_path_token(value):
    return "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "-" for ch in str(value))


def _resolve_path(path):
    return path if os.path.isabs(path) else os.path.abspath(path)


def _reserve_group_dir(results_root, base_group_name):
    candidate = os.path.join(results_root, base_group_name)
    if not os.path.exists(candidate):
        os.makedirs(candidate)
        return base_group_name, candidate

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    for repeat_idx in range(1, 1000):
        repeated = f"{base_group_name}_repeat{repeat_idx:03d}_{timestamp}"
        repeated_dir = os.path.join(results_root, repeated)
        if not os.path.exists(repeated_dir):
            os.makedirs(repeated_dir)
            return repeated, repeated_dir

    raise RuntimeError("Unable to reserve a non-overwriting experiment group directory.")


def _make_group(args, dry_run=False):
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = args.experiment_name or "benchmark_suite"
    base_group_name = _safe_path_token(f"{timestamp}_{name}")
    args.results_root = _resolve_path(args.results_root)
    if dry_run:
        return base_group_name, os.path.join(args.results_root, base_group_name)
    os.makedirs(args.results_root, exist_ok=True)
    return _reserve_group_dir(args.results_root, base_group_name)


def _build_command(args, dataset, mechanism, seed, experiment_group, task_id, extra_args):
    command = [
        sys.executable,
        "run_experiment.py",
        dataset,
        mechanism,
        "--seed",
        str(seed),
        "--n_rounds",
        str(args.n_rounds),
        "--n_learners",
        str(args.n_learners),
        "--bz",
        str(args.bz),
        "--lr",
        str(args.lr),
        "--lr_scheduler",
        args.lr_scheduler,
        "--lr_schedule_clock",
        args.lr_schedule_clock,
        "--log_freq",
        str(args.log_freq),
        "--device",
        args.device,
        "--optimizer",
        args.optimizer,
        "--sampling_rate",
        str(args.sampling_rate),
        "--incentive_alpha",
        str(args.incentive_alpha),
        "--incentive_beta",
        str(args.incentive_beta),
        "--incentive_gamma",
        str(args.incentive_gamma),
        "--fixed_participation_cost",
        str(args.fixed_participation_cost),
        "--privacy_opportunity_cost",
        str(args.privacy_opportunity_cost),
        "--round_budget",
        str(args.round_budget),
        "--total_budget",
        str(args.total_budget),
        "--carbon_mode",
        args.carbon_mode,
        "--cost_mode",
        args.cost_mode,
        "--availability_mode",
        args.availability_mode,
        "--selection_rule",
        args.selection_rule,
        "--min_selected_clients",
        str(args.min_selected_clients),
        "--min_model_coverage",
        str(args.min_model_coverage),
        "--utility_guard",
        args.utility_guard,
        "--min_round_platform_utility",
        str(args.min_round_platform_utility),
        "--platform_value_max",
        str(args.platform_value_max),
        "--saturation_xi",
        str(args.saturation_xi),
        "--platform_carbon_weight",
        str(args.platform_carbon_weight),
        "--lyapunov_nu",
        str(args.lyapunov_nu),
        "--min_participation_rate",
        str(args.min_participation_rate),
        "--fptas_epsilon",
        str(args.fptas_epsilon),
        "--fptas_additive_tolerance",
        str(args.fptas_additive_tolerance),
        "--carbon_utility_scale",
        str(args.carbon_utility_scale),
        "--oort_exploration_rate",
        str(args.oort_exploration_rate),
        "--oort_system_penalty",
        str(args.oort_system_penalty),
        "--oort_preferred_duration",
        str(args.oort_preferred_duration),
        "--oort_pacer_step",
        str(args.oort_pacer_step),
        "--oort_pacer_window",
        str(args.oort_pacer_window),
        "--oort_duration_ema",
        str(args.oort_duration_ema),
        "--cafe_utility_weight",
        str(args.cafe_utility_weight),
        "--cafe_carbon_budget_ratio",
        str(args.cafe_carbon_budget_ratio),
        "--cafe_initial_queue",
        str(args.cafe_initial_queue),
        "--max_clients",
        str(args.max_clients),
        "--results_root",
        experiment_group,
        "--experiment_group",
        ".",
        "--suite_task_id",
        task_id,
    ]
    if args.target_accuracy > 0:
        command.extend(["--target_accuracy", str(args.target_accuracy)])
    if args.offload_client_models:
        command.append("--offload_client_models")
    command.extend(extra_args)
    return command


def run_suite(args, extra_args):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    datasets = _csv_values(args.datasets)
    seeds = _csv_values(args.seeds, int)
    mechanisms = _csv_values(args.mechanisms)
    unsupported = sorted(set(mechanisms) - INCENTIVE_MECHANISMS)
    if unsupported:
        raise ValueError(f"Unsupported mechanisms: {', '.join(unsupported)}")
    experiment_group, experiment_group_dir = _make_group(args, dry_run=args.dry_run)
    analysis_output_dir = os.path.join(experiment_group_dir, "_analysis")

    print(f"Experiment group: {experiment_group_dir}", flush=True)
    print(f"Analysis output: {analysis_output_dir}", flush=True)

    commands = []
    tasks = []
    task_commands = []
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "package_type": "benchmark_suite",
        "experiment_group": experiment_group,
        "experiment_group_dir": experiment_group_dir,
        "analysis_output_dir": analysis_output_dir,
        "created_at_utc": utc_now_iso(),
        "status": "planned" if args.dry_run else "running",
        "analysis_status": "not_started",
        "datasets": datasets,
        "seeds": seeds,
        "mechanisms": mechanisms,
        "n_rounds": args.n_rounds,
        "device": args.device,
        "args": vars(args),
        "extra_args": extra_args,
        "commands": commands,
        "runs": tasks,
    }

    task_number = 0
    for dataset in datasets:
        for seed in seeds:
            for mechanism in mechanisms:
                task_number += 1
                task_id = _safe_path_token(
                    f"task{task_number:04d}_{dataset}_seed{seed}_{mechanism}"
                )
                command = _build_command(
                    args,
                    dataset,
                    mechanism,
                    seed,
                    experiment_group_dir,
                    task_id,
                    extra_args,
                )
                command_text = " ".join(shlex.quote(part) for part in command)
                commands.append(command_text)
                task_commands.append(command)
                tasks.append({
                    "task_id": task_id,
                    "dataset": dataset,
                    "seed": seed,
                    "mechanism": mechanism,
                    "command": command_text,
                    "status": "pending",
                })
                print(command_text, flush=True)

    if not args.dry_run:
        with open(os.path.join(experiment_group_dir, "commands.txt"), "w", encoding="utf-8") as command_file:
            command_file.write("\n".join(commands))
            command_file.write("\n")
        manifest_path = os.path.join(experiment_group_dir, "manifest.json")
        write_json(manifest_path, manifest)

        for task, command in zip(tasks, task_commands):
            task["status"] = "running"
            task["started_at_utc"] = utc_now_iso()
            write_json(manifest_path, manifest)
            try:
                subprocess.check_call(command, cwd=script_dir)
            except subprocess.CalledProcessError as error:
                task["status"] = "failed"
                task["finished_at_utc"] = utc_now_iso()
                task["return_code"] = error.returncode
                manifest["status"] = "failed"
                write_json(manifest_path, manifest)
                raise
            task["status"] = "completed"
            task["finished_at_utc"] = utc_now_iso()
            task["return_code"] = 0
            write_json(manifest_path, manifest)

        manifest["status"] = "completed"
        manifest["finished_at_utc"] = utc_now_iso()
        write_json(manifest_path, manifest)

    if args.skip_analysis:
        if not args.dry_run:
            manifest["analysis_status"] = "skipped"
            write_json(os.path.join(experiment_group_dir, "manifest.json"), manifest)
        return

    analysis_command = [
        sys.executable,
        "analyze_incentive_results.py",
        "--results_root",
        experiment_group_dir,
        "--output_dir",
        analysis_output_dir,
        "--require_complete",
    ]
    print(" ".join(shlex.quote(part) for part in analysis_command), flush=True)
    if not args.dry_run:
        manifest["analysis_status"] = "running"
        write_json(os.path.join(experiment_group_dir, "manifest.json"), manifest)
        try:
            subprocess.check_call(analysis_command, cwd=script_dir)
        except subprocess.CalledProcessError:
            manifest["analysis_status"] = "failed"
            write_json(os.path.join(experiment_group_dir, "manifest.json"), manifest)
            raise
        manifest["analysis_status"] = "completed"
        write_json(os.path.join(experiment_group_dir, "manifest.json"), manifest)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default="emnist,cifar10,cifar100,femnist")
    parser.add_argument("--seeds", default="1234,2024,3407,45231,9876")
    parser.add_argument("--mechanisms", default=",".join(DEFAULT_MECHANISMS))
    parser.add_argument("--n_rounds", type=int, default=100)
    parser.add_argument("--n_learners", type=int, default=1)
    parser.add_argument("--bz", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--lr_scheduler", default="multi_step")
    parser.add_argument("--lr_schedule_clock", choices=("global_round", "local_update"), default="local_update")
    parser.add_argument("--log_freq", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--offload_client_models", action="store_true")
    parser.add_argument("--optimizer", default="sgd")
    parser.add_argument("--sampling_rate", type=float, default=0.1)
    parser.add_argument("--incentive_alpha", type=float, default=1.0)
    parser.add_argument("--incentive_beta", type=float, default=0.5)
    parser.add_argument("--incentive_gamma", type=float, default=0.0)
    parser.add_argument("--fixed_participation_cost", type=float, default=0.0)
    parser.add_argument("--privacy_opportunity_cost", type=float, default=0.0)
    parser.add_argument("--round_budget", type=float, default=100.0)
    parser.add_argument("--total_budget", type=float, default=10000.0)
    parser.add_argument("--carbon_mode", default="periodic")
    parser.add_argument("--cost_mode", default="grouped")
    parser.add_argument("--availability_mode", default="grouped")
    parser.add_argument("--selection_rule", default="fptas")
    parser.add_argument("--min_selected_clients", type=int, default=0)
    parser.add_argument("--min_model_coverage", type=float, default=0.0)
    parser.add_argument(
        "--utility_guard",
        choices=("none", "exact_prune", "skip_round"),
        default="none",
    )
    parser.add_argument("--min_round_platform_utility", type=float, default=0.0)
    parser.add_argument("--platform_value_max", type=float, default=100.0)
    parser.add_argument("--saturation_xi", type=float, default=10.0)
    parser.add_argument("--platform_carbon_weight", type=float, default=1.0)
    parser.add_argument("--lyapunov_nu", type=float, default=1.0)
    parser.add_argument("--min_participation_rate", type=float, default=0.05)
    parser.add_argument("--fptas_epsilon", type=float, default=0.1)
    parser.add_argument("--fptas_additive_tolerance", type=float, default=10.0)
    parser.add_argument("--carbon_utility_scale", type=float, default=0.01)
    parser.add_argument("--oort_exploration_rate", type=float, default=0.2)
    parser.add_argument("--oort_system_penalty", type=float, default=2.0)
    parser.add_argument("--oort_preferred_duration", type=float, default=-1.0)
    parser.add_argument("--oort_pacer_step", type=float, default=0.1)
    parser.add_argument("--oort_pacer_window", type=int, default=5)
    parser.add_argument("--oort_duration_ema", type=float, default=0.5)
    parser.add_argument("--cafe_utility_weight", type=float, default=1.0)
    parser.add_argument("--cafe_carbon_budget_ratio", type=float, default=0.7)
    parser.add_argument("--cafe_initial_queue", type=float, default=0.1)
    parser.add_argument("--max_clients", type=int, default=200)
    parser.add_argument("--target_accuracy", type=float, default=0.0)
    parser.add_argument("--results_root", default="experiment_results")
    parser.add_argument("--output_dir", default="experiment_analysis")
    parser.add_argument("--experiment_name", default="benchmark_suite")
    parser.add_argument("--skip_analysis", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    args, extra_args = parser.parse_known_args()
    if extra_args and extra_args[0] == "--":
        extra_args = extra_args[1:]
    return args, extra_args


def main():
    args, extra_args = parse_args()
    run_suite(args, extra_args)


if __name__ == "__main__":
    main()
