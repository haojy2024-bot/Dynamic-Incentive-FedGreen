"""Analyze Dynamic Incentive-FedGreen experiment outputs.

Usage:
    python analyze_incentive_results.py --results_root experiment_results --output_dir experiment_analysis
"""
import argparse
import csv
from datetime import datetime
import glob
import json
import os

import pandas as pd
import matplotlib.pyplot as plt

from experiment_artifacts import (
    SCHEMA_VERSION,
    SUPPORTED_SCHEMA_VERSIONS,
    file_sha256,
    fs_path,
)


def _safe_path_token(value):
    return "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "-" for ch in str(value))


def _load_csvs(results_root, filename, paths=None):
    if paths is None:
        paths = glob.glob(os.path.join(results_root, "**", filename), recursive=True)
    paths = sorted(set(os.path.abspath(path) for path in paths))
    frames = []
    for path in paths:
        frame = pd.read_csv(fs_path(path))
        frame["source_path"] = path
        fallback_result_id = os.path.basename(os.path.dirname(path))
        if "result_id" in frame:
            frame["source_result_id"] = frame["result_id"].fillna(fallback_result_id)
        else:
            frame["source_result_id"] = fallback_result_id
        relative_parent = os.path.relpath(os.path.dirname(path), results_root)
        parts = relative_parent.split(os.sep)
        if "experiment_group" not in frame:
            frame["experiment_group"] = parts[0] if len(parts) > 1 else ""
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _read_json(path):
    with open(fs_path(path), "r", encoding="utf-8") as handle:
        return json.load(handle)


def _resolve_artifact_path(results_root, value):
    if not value:
        return ""
    return os.path.abspath(value if os.path.isabs(value) else os.path.join(results_root, value))


def _resolve_index_artifact_path(results_root, index_row, column):
    """Resolve stored paths, rebasing downloaded Linux packages without mutating them."""
    stored_value = index_row.get(column, "")
    resolved = _resolve_artifact_path(results_root, stored_value)
    if resolved and os.path.isfile(fs_path(resolved)):
        return resolved
    run_key = str(index_row.get("run_key", "")).replace("\\", "/").strip("/")
    filename = str(stored_value).replace("\\", "/").rsplit("/", 1)[-1]
    if not run_key or not filename or filename in {".", ".."}:
        return resolved
    root = os.path.abspath(results_root)
    fallback = os.path.abspath(os.path.join(root, *run_key.split("/"), filename))
    try:
        inside_package = os.path.commonpath([root, fallback]) == root
    except ValueError:
        inside_package = False
    if not inside_package:
        raise RuntimeError(f"rebased artifact path escapes the result package: {column}")
    return fallback


def _integrity_issues(artifact_manifest_path):
    issues = []
    result_dir = os.path.dirname(artifact_manifest_path)
    with open(fs_path(artifact_manifest_path), "r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    canonical_rows = [row for row in rows if str(row.get("canonical", "0")) == "1"]
    if not canonical_rows:
        return ["artifact_manifest.csv has no canonical artifacts"]
    for row in canonical_rows:
        relative_path = row.get("relative_path", "")
        artifact_path = os.path.join(result_dir, relative_path.replace("/", os.sep))
        if not os.path.isfile(fs_path(artifact_path)):
            issues.append(f"canonical artifact is missing: {relative_path}")
            continue
        expected_hash = row.get("sha256", "")
        if not expected_hash or file_sha256(artifact_path) != expected_hash:
            issues.append(f"canonical artifact hash mismatch: {relative_path}")
    return issues


def _indexed_run_sources(results_root):
    manifest_path = os.path.join(results_root, "manifest.json")
    index_path = os.path.join(results_root, "index.csv")
    report = []
    issues = []
    if not os.path.isfile(fs_path(manifest_path)):
        report.append({
            "validation_status": "unverified",
            "issue": "manifest.json is missing; legacy recursive discovery was used",
        })
        return None, report, [report[-1]["issue"]]

    manifest = _read_json(manifest_path)
    tasks = manifest.get("runs") or []
    manifest_schema = str(manifest.get("schema_version", ""))
    if not tasks:
        report.append({
            "validation_status": "unverified",
            "issue": "manifest.json does not contain an expected runs list",
        })
        return None, report, [report[-1]["issue"]]

    index_rows = []
    if os.path.isfile(fs_path(index_path)):
        with open(fs_path(index_path), "r", newline="", encoding="utf-8") as handle:
            index_rows = list(csv.DictReader(handle))
    rows_by_task = {}
    for row in index_rows:
        rows_by_task.setdefault(row.get("suite_task_id", ""), []).append(row)

    source_columns = {
        "global_rounds": "global_rounds_csv",
        "client_rounds": "client_rounds_csv",
        "summary": "summary_csv",
    }
    sources = {name: [] for name in source_columns}
    for task in tasks:
        task_id = task.get("task_id", "")
        task_issues = []
        matches = rows_by_task.get(task_id, [])
        index_row = matches[0] if len(matches) == 1 else None
        if task.get("status") != "completed":
            task_issues.append(f"manifest task status is {task.get('status', 'missing')}")
        if not matches:
            task_issues.append("completed run is missing from index.csv")
        elif len(matches) > 1:
            task_issues.append("suite_task_id occurs more than once in index.csv")

        status_value = "missing"
        resolved_paths = {}
        if index_row is not None:
            index_schema = str(index_row.get("schema_version", ""))
            if index_schema not in SUPPORTED_SCHEMA_VERSIONS:
                task_issues.append("index schema_version is not supported")
            elif manifest_schema and index_schema != manifest_schema:
                task_issues.append("index and manifest schema_version values do not match")
            if index_row.get("status") != "completed":
                task_issues.append(f"index status is {index_row.get('status', 'missing')}")
            status_path = _resolve_index_artifact_path(results_root, index_row, "run_status_json")
            if not os.path.isfile(fs_path(status_path)):
                task_issues.append("run_status.json is missing")
            else:
                status_value = _read_json(status_path).get("status", "missing")
                if status_value != "completed":
                    task_issues.append(f"run status is {status_value}")
            for table, column in source_columns.items():
                artifact_path = _resolve_index_artifact_path(results_root, index_row, column)
                resolved_paths[table] = artifact_path
                if not os.path.isfile(fs_path(artifact_path)):
                    task_issues.append(f"{column} is missing")
            for column in ("run_config_json", "artifact_manifest_csv"):
                artifact_path = _resolve_index_artifact_path(results_root, index_row, column)
                if not os.path.isfile(fs_path(artifact_path)):
                    task_issues.append(f"{column} is missing")
                elif column == "artifact_manifest_csv":
                    task_issues.extend(_integrity_issues(artifact_path))

        if manifest_schema not in SUPPORTED_SCHEMA_VERSIONS:
            task_issues.append("manifest schema_version is not supported")

        validation_status = "complete" if not task_issues else "incomplete"
        report.append({
            "task_id": task_id,
            "dataset": task.get("dataset", ""),
            "seed": task.get("seed", ""),
            "mechanism": task.get("mechanism", ""),
            "manifest_status": task.get("status", ""),
            "index_match_count": len(matches),
            "run_status": status_value,
            "validation_status": validation_status,
            "issue": "; ".join(task_issues),
            **{f"{table}_path": resolved_paths.get(table, "") for table in source_columns},
        })
        if task_issues:
            issues.extend(f"{task_id}: {issue}" for issue in task_issues)
        else:
            for table, artifact_path in resolved_paths.items():
                sources[table].append(artifact_path)

    return sources, report, issues


def _reserve_output_dir(output_dir, repeat_inside=False):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        return output_dir
    if not os.listdir(output_dir):
        return output_dir

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    for repeat_idx in range(1, 1000):
        repeated_name = f"repeat{repeat_idx:03d}_{timestamp}"
        repeated = os.path.join(output_dir, repeated_name) if repeat_inside else f"{output_dir}_{repeated_name}"
        if not os.path.exists(repeated):
            os.makedirs(repeated)
            return repeated

    raise RuntimeError("Unable to reserve a non-overwriting analysis directory.")


def _looks_like_result_group(results_root):
    if glob.glob(os.path.join(results_root, "**", "summary.csv"), recursive=True):
        return True
    if glob.glob(os.path.join(results_root, "**", "global_rounds.csv"), recursive=True):
        return True
    if glob.glob(os.path.join(results_root, "**", "client_rounds.csv"), recursive=True):
        return True
    return False


def _resolve_analysis_output_dir(results_root, output_dir, analysis_group="", analysis_name="analysis"):
    if os.path.basename(os.path.normpath(output_dir)) == "_analysis":
        return _reserve_output_dir(output_dir, repeat_inside=True)
    if analysis_group:
        group = _safe_path_token(analysis_group)
    elif _looks_like_result_group(results_root):
        group = _safe_path_token(os.path.basename(os.path.normpath(results_root)))
    else:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        group = _safe_path_token(f"{timestamp}_{analysis_name or 'analysis'}")
    return _reserve_output_dir(os.path.join(output_dir, group))


def _coerce_numeric(df, columns):
    for column in columns:
        if column in df:
            df[column] = pd.to_numeric(df[column], errors="coerce")


def _save_scatter(df, x, y, output_path, color=None):
    plt.figure(figsize=(6, 4))
    if color and color in df:
        for label, group in df.groupby(color):
            plt.scatter(group[x], group[y], s=10, alpha=0.45, label=str(label))
        plt.legend()
    else:
        plt.scatter(df[x], df[y], s=10, alpha=0.45)
    plt.xlabel(x)
    plt.ylabel(y)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def _save_line(df, x, y, group, output_path):
    plt.figure(figsize=(6, 4))
    for label, group_df in df.groupby(group):
        line_df = group_df.groupby(x)[y].mean().reset_index()
        plt.plot(line_df[x], line_df[y], marker="o", label=str(label))
    plt.xlabel(x)
    plt.ylabel(y)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def _line_plot_data(df, x, y, group):
    rows = []
    for label, group_df in df.groupby(group):
        line_df = group_df.groupby(x)[y].mean().reset_index()
        line_df[group] = label
        line_df["metric"] = y
        line_df["value"] = line_df[y]
        rows.append(line_df[[group, x, "metric", "value"]])
    if not rows:
        return pd.DataFrame(columns=[group, x, "metric", "value"])
    return pd.concat(rows, ignore_index=True)


def _save_summary_bar(df, metric, output_path):
    if metric not in df:
        return pd.DataFrame()
    grouped = df.groupby(["dataset", "mechanism"])[metric].mean().reset_index()
    for dataset, dataset_df in grouped.groupby("dataset"):
        plt.figure(figsize=(8, 4))
        plt.bar(dataset_df["mechanism"], dataset_df[metric])
        plt.xlabel("mechanism")
        plt.ylabel(metric)
        plt.xticks(rotation=35, ha="right")
        plt.tight_layout()
        dataset_path = output_path.replace(".png", f"_{dataset}.png")
        plt.savefig(dataset_path)
        plt.close()
    grouped["metric"] = metric
    grouped["value"] = grouped[metric]
    return grouped[["dataset", "mechanism", "metric", "value"]]


def _save_pareto(df, output_path):
    required = {"total_carbon", "final_accuracy", "mechanism"}
    if not required.issubset(set(df.columns)):
        return
    plt.figure(figsize=(7, 5))
    for mechanism, group in df.groupby("mechanism"):
        plt.scatter(group["total_carbon"], group["final_accuracy"], label=mechanism, alpha=0.75)
    plt.xlabel("total_carbon")
    plt.ylabel("final_accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def analyze(
        results_root, output_dir, analysis_group="", analysis_name="analysis",
        require_complete=False,
):
    results_root = os.path.abspath(results_root)
    output_dir = _resolve_analysis_output_dir(results_root, output_dir, analysis_group, analysis_name)
    figures_dir = os.path.join(output_dir, "figures")
    figure_data_dir = os.path.join(output_dir, "figure_data")
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(figure_data_dir, exist_ok=True)
    print(f"Saving analysis outputs to {output_dir}", flush=True)
    indexed_sources, completeness_rows, completeness_issues = _indexed_run_sources(results_root)
    pd.DataFrame(completeness_rows).to_csv(
        os.path.join(output_dir, "completeness_report.csv"), index=False
    )
    if completeness_issues:
        for issue in completeness_issues:
            print(f"Completeness warning: {issue}", flush=True)
        if require_complete:
            raise RuntimeError(
                "Experiment package is incomplete; see completeness_report.csv for details."
            )

    if indexed_sources is None:
        client_df = _load_csvs(results_root, "client_rounds.csv")
        global_df = _load_csvs(results_root, "global_rounds.csv")
        summary_df = _load_csvs(results_root, "summary.csv")
    else:
        client_df = _load_csvs(
            results_root, "client_rounds.csv", indexed_sources["client_rounds"]
        )
        global_df = _load_csvs(
            results_root, "global_rounds.csv", indexed_sources["global_rounds"]
        )
        summary_df = _load_csvs(
            results_root, "summary.csv", indexed_sources["summary"]
        )

    observed_schemas = set()
    for frame in (client_df, global_df, summary_df):
        if "schema_version" in frame:
            observed_schemas.update(str(value) for value in frame["schema_version"].dropna().unique())
    if len(observed_schemas) > 1:
        raise RuntimeError(
            "Result schemas must not be merged in one analysis: "
            + ", ".join(sorted(observed_schemas))
        )

    _coerce_numeric(client_df, ["selected", "d_i", "g_i", "c_i", "p_i", "payment", "utility", "carbon", "alpha", "beta", "gamma", "round_budget", "sampling_rate"])
    _coerce_numeric(global_df, ["round", "accuracy", "loss", "total_carbon", "total_payment", "participation_gini", "alpha", "beta", "gamma", "round_budget", "sampling_rate"])
    _coerce_numeric(summary_df, ["final_accuracy", "total_carbon", "carbon_per_accuracy", "total_payment", "participation_gini", "alpha", "beta", "gamma", "round_budget", "sampling_rate"])

    source_rows = []
    for name, frame in [("client_rounds", client_df), ("global_rounds", global_df), ("summary", summary_df)]:
        if not frame.empty:
            frame.to_csv(os.path.join(output_dir, f"{name}_all_runs.csv"), index=False)
            for source_path in sorted(frame["source_path"].dropna().unique()):
                source_rows.append({"table": name, "source_path": source_path})
    pd.DataFrame(source_rows).to_csv(os.path.join(output_dir, "analysis_sources.csv"), index=False)

    if not client_df.empty:
        selected = client_df[client_df["selected"] == 1].copy()
        selected.to_csv(os.path.join(figure_data_dir, "property_scatter_selected_clients.csv"), index=False)
        correlations = []
        group_keys = [
            "source_result_id", "run_id", "method", "mechanism", "dataset", "seed",
            "config_hash", "alpha", "beta", "gamma", "ablation",
        ]
        available_group_keys = [key for key in group_keys if key in selected]
        for group_values, group in selected.groupby(available_group_keys):
            if not isinstance(group_values, tuple):
                group_values = (group_values,)
            row = dict(zip(available_group_keys, group_values))
            row.update({
                "spearman_g_i_p_i": group["g_i"].corr(group["p_i"], method="spearman"),
                "spearman_d_i_p_i": group["d_i"].corr(group["p_i"], method="spearman"),
                "spearman_c_i_p_i": group["c_i"].corr(group["p_i"], method="spearman"),
            })
            correlations.append(row)
        pd.DataFrame(correlations).to_csv(os.path.join(figure_data_dir, "property_correlations.csv"), index=False)

        _save_scatter(selected, "g_i", "p_i", os.path.join(figures_dir, "property_1_carbon_vs_p.png"), color="group")
        _save_scatter(selected, "d_i", "p_i", os.path.join(figures_dir, "property_2_data_value_vs_p.png"), color="group")
        _save_scatter(selected, "c_i", "p_i", os.path.join(figures_dir, "property_cost_vs_p.png"), color="group")

        fairness_keys = [key for key in ["source_result_id", "method", "mechanism", "dataset", "seed", "client_id", "group"] if key in client_df]
        fairness = client_df.groupby(fairness_keys)["selected"].sum().reset_index()
        fairness.to_csv(os.path.join(figure_data_dir, "participation_counts.csv"), index=False)

    if not global_df.empty:
        line_sources = []
        for metric in ["total_carbon", "accuracy", "participation_gini"]:
            if metric in global_df:
                line_sources.append(_line_plot_data(global_df, "round", metric, "mechanism"))
        if line_sources:
            pd.concat(line_sources, ignore_index=True).to_csv(
                os.path.join(figure_data_dir, "line_plot_round_means.csv"),
                index=False
            )
        _save_line(global_df, "round", "total_carbon", "mechanism", os.path.join(figures_dir, "carbon_by_mechanism.png"))
        _save_line(global_df, "round", "accuracy", "mechanism", os.path.join(figures_dir, "accuracy_by_mechanism.png"))
        if "participation_gini" in global_df:
            _save_line(global_df, "round", "participation_gini", "mechanism", os.path.join(figures_dir, "fairness_gini_by_mechanism.png"))

    if not summary_df.empty:
        summary_df.to_csv(os.path.join(output_dir, "summary_all_runs.csv"), index=False)
        pareto_columns = [column for column in ["total_carbon", "final_accuracy", "mechanism", "dataset", "seed"] if column in summary_df]
        summary_df[pareto_columns].to_csv(
            os.path.join(figure_data_dir, "pareto_accuracy_carbon.csv"),
            index=False
        )
        _save_pareto(summary_df, os.path.join(figures_dir, "pareto_accuracy_carbon.png"))
        bar_sources = [
            _save_summary_bar(summary_df, "final_accuracy", os.path.join(figures_dir, "bar_final_accuracy.png")),
            _save_summary_bar(summary_df, "total_carbon", os.path.join(figures_dir, "bar_total_carbon.png")),
            _save_summary_bar(summary_df, "carbon_per_accuracy", os.path.join(figures_dir, "bar_carbon_per_accuracy.png")),
            _save_summary_bar(summary_df, "total_payment", os.path.join(figures_dir, "bar_total_payment.png")),
            _save_summary_bar(summary_df, "participation_gini", os.path.join(figures_dir, "bar_participation_gini.png")),
        ]
        bar_sources = [frame for frame in bar_sources if not frame.empty]
        if bar_sources:
            pd.concat(bar_sources, ignore_index=True).to_csv(
                os.path.join(figure_data_dir, "summary_bar_means.csv"),
                index=False
            )
        if "beta" in summary_df and summary_df["beta"].notna().any():
            beta_summary = summary_df.groupby(["method", "mechanism", "dataset", "alpha", "beta", "ablation"])[
                ["final_accuracy", "total_carbon", "carbon_per_accuracy", "total_payment"]
            ].mean().reset_index()
            beta_summary.to_csv(os.path.join(output_dir, "beta_sensitivity_summary.csv"), index=False)
        if "gamma" in summary_df and summary_df["gamma"].notna().any():
            gamma_summary = summary_df.groupby(["method", "mechanism", "dataset", "beta", "gamma", "ablation"])[
                ["participation_gini", "total_carbon", "total_payment", "final_accuracy"]
            ].mean().reset_index()
            gamma_summary.to_csv(os.path.join(output_dir, "gamma_fairness_summary.csv"), index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_root", default="experiment_results")
    parser.add_argument("--output_dir", default="experiment_analysis")
    parser.add_argument("--analysis_group", default="")
    parser.add_argument("--analysis_name", default="analysis")
    parser.add_argument(
        "--require_complete",
        action="store_true",
        help="fail unless every manifest task has a completed indexed run and canonical files",
    )
    args = parser.parse_args()
    analyze(
        args.results_root,
        args.output_dir,
        args.analysis_group,
        args.analysis_name,
        require_complete=args.require_complete,
    )


if __name__ == "__main__":
    main()
