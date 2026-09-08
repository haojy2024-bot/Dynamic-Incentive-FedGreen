"""Reproducible descriptive audit for the schema-2.5 S2 utility-safe package.

This script deliberately treats dataset x mechanism x seed as the replicate.
It does not calculate inferential statistics when only one seed per dataset is
present.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utility_accounting import build_settled_rounds, verify_run_artifacts, validate_round_history


DISPLAY_NAMES = {"Fair-Incentive-FedGreen": "DICFL"}
PLOT_LABELS = {"Oort": "Oort (adapted)", "CAFE": "CAFE (adapted)"}
METHOD_ORDER = ["FedAvg-Random", "Oort", "FedGreen", "CAFE", "DICFL"]
COLORS = {
    "FedAvg-Random": "#4C78A8",
    "Oort": "#F58518",
    "FedGreen": "#54A24B",
    "CAFE": "#B279A2",
    "DICFL": "#D62728",
}
LINESTYLES = {
    "FedAvg-Random": "-",
    "Oort": "--",
    "FedGreen": "-.",
    "CAFE": ":",
    "DICFL": "-",
}
RUN_CONFIG_BY_ID: dict[str, dict] = {}

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "font.size": 7,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})


def _read_runs(package: Path, *, payment_source="client", dataset=None, seed=None):
    summaries = []
    global_frames = []
    client_frames = []
    configs = []
    fingerprints = []
    for summary_path in package.rglob("summary.csv"):
        run_dir = summary_path.parent
        config_path = run_dir / "run_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        run = config["run"]
        if dataset is not None and str(run["dataset"]) != str(dataset):
            continue
        if seed is not None and int(run["seed"]) != seed:
            continue
        verify_run_artifacts(run_dir, include_clients=payment_source == "client")
        summary = pd.read_csv(summary_path)
        global_df = pd.read_csv(run_dir / "global_rounds.csv")
        client_df = (pd.read_csv(run_dir / "client_rounds.csv")
                     if payment_source == "client" else pd.DataFrame(columns=["dataset", "seed", "method", "selected", "available", "run_id", "round"]))
        validate_round_history(global_df, config, summary)
        config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
        dataset_manifest = json.loads(
            (run_dir / "data_artifacts" / "dataset_manifest.json").read_text(encoding="utf-8")
        )
        summaries.append(summary)
        global_frames.append(global_df)
        client_frames.append(client_df)
        configs.append(config)
        fingerprints.append(
            {
                "dataset": str(summary["dataset"].iloc[0]),
                "seed": int(summary["seed"].iloc[0]),
                "fingerprint": dataset_manifest["partition_fingerprint_sha256"],
            }
        )
    if not summaries:
        raise RuntimeError(f"No runs found under {package}")
    return (
        pd.concat(summaries, ignore_index=True),
        pd.concat(global_frames, ignore_index=True),
        pd.concat(client_frames, ignore_index=True),
        configs,
        fingerprints,
    )


def _method_name(series: pd.Series) -> pd.Series:
    return series.replace(DISPLAY_NAMES)


def _slug(value: object) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_").lower()


def _target_stats(frame: pd.DataFrame, threshold: float):
    reached = frame.loc[frame["accuracy"] >= threshold]
    if reached.empty:
        return np.nan, np.nan
    target_round = int(reached.iloc[0]["round"])
    target_carbon = float(frame.loc[frame["round"] <= target_round, "total_carbon"].sum())
    return target_round, target_carbon


def build_method_summary(summary: pd.DataFrame, global_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, seed, method), frame in global_df.groupby(["dataset", "seed", "method"]):
        frame = frame.sort_values("round")
        summary_row = summary[
            (summary["dataset"] == dataset)
            & (summary["seed"] == seed)
            & (summary["method"] == method)
        ].iloc[0]
        round_075, carbon_075 = _target_stats(frame, 0.75)
        rows.append(
            {
                "dataset": dataset,
                "seed": int(seed),
                "method": DISPLAY_NAMES.get(method, method),
                "final_accuracy": float(summary_row["final_accuracy"]),
                "last10_accuracy_mean": float(frame.tail(10)["accuracy"].mean()),
                "last10_accuracy_std": float(frame.tail(10)["accuracy"].std(ddof=1)),
                "mean_round_accuracy": float(frame["accuracy"].mean()),
                "best_accuracy": float(frame["accuracy"].max()),
                "final_loss": float(summary_row["final_loss"]),
                "total_carbon": float(summary_row["total_carbon"]),
                "computation_carbon": float(frame["computation_carbon"].sum()),
                "communication_carbon": float(frame["communication_carbon"].sum()),
                "target_075_round": round_075,
                "target_075_carbon": carbon_075,
                "total_payment": float(summary_row["total_payment"]),
                "budget_utilization": float(summary_row["total_payment"] / summary_row["total_budget"]),
                "platform_utility": float(summary_row["platform_utility"]),
                "social_welfare": float(summary_row["social_welfare"]),
                "participation_gini": float(summary_row["participation_gini"]),
                "min_eligibility_conditioned_rate": float(
                    summary_row["min_eligibility_conditioned_rate"]
                ),
                "empty_rounds": int(summary_row["empty_rounds"]),
                "mean_selected_count": float(summary_row["mean_selected_count"]),
                "max_single_round_accuracy_drop": float(
                    summary_row["max_single_round_accuracy_drop"]
                ),
            }
        )
    result = pd.DataFrame(rows)
    result["method"] = pd.Categorical(result["method"], METHOD_ORDER, ordered=True)
    return result.sort_values(["dataset", "seed", "method"]).reset_index(drop=True)


def build_pairwise_descriptive(method_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, seed), group in method_summary.groupby(["dataset", "seed"], observed=True):
        dicfl_rows = group[group["method"] == "DICFL"]
        if dicfl_rows.empty:
            continue
        dicfl = dicfl_rows.iloc[0]
        for _, other in group[group["method"] != "DICFL"].iterrows():
            rows.append(
                {
                    "dataset": dataset,
                    "seed": int(seed),
                    "comparison": f"DICFL vs {other['method']}",
                    "accuracy_difference_pp": 100 * (dicfl["final_accuracy"] - other["final_accuracy"]),
                    "carbon_difference": dicfl["total_carbon"] - other["total_carbon"],
                    "carbon_reduction_fraction": 1 - dicfl["total_carbon"] / other["total_carbon"],
                    "platform_utility_difference": dicfl["platform_utility"] - other["platform_utility"],
                    "social_welfare_difference": dicfl["social_welfare"] - other["social_welfare"],
                    "participation_gini_difference": dicfl["participation_gini"]
                    - other["participation_gini"],
                }
            )
    return pd.DataFrame(rows)


def _config_run_id(config: dict) -> str | None:
    run_id = config.get("run_id")
    if run_id is not None:
        return str(run_id)
    run_meta = config.get("run", {})
    run_id = run_meta.get("run_id") or run_meta.get("result_id")
    return None if run_id is None else str(run_id)


def _matches_configured_horizons(global_df, configs):
    """Accept complete configured histories without assuming a 100-round run."""
    return bool(configs) and all(
        global_df.loc[global_df.run_id.astype(str).eq(_config_run_id(config)), "round"].tolist()
        == list(range(1, int(config["arguments"]["n_rounds"]) + 1))
        for config in configs
    )


def build_payment_aligned_utility_rounds(
    global_df: pd.DataFrame, client_df: pd.DataFrame | None = None,
    *, payment_source: str = "client",
) -> pd.DataFrame:
    """Fixed-rule ex-post settlement; never impute missing client payments."""
    result = build_settled_rounds(
        global_df, RUN_CONFIG_BY_ID, clients=client_df, source=payment_source,
    )
    result["display_method"] = _method_name(result["method"])
    result = result.sort_values(["dataset", "seed", "display_method", "round"])
    group_cols = ["dataset", "seed", "display_method"]
    result["cumulative_platform_utility_aligned"] = result.groupby(
        group_cols, observed=True
    )["platform_utility_aligned"].cumsum()
    result["platform_utility_aligned_rolling_mean_5"] = result.groupby(
        group_cols, observed=True
    )["platform_utility_aligned"].transform(
        lambda values: values.rolling(window=5, min_periods=1).mean()
    )
    return result


def build_aligned_utility_summary(aligned_rounds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, seed, method), frame in aligned_rounds.groupby(
        ["dataset", "seed", "display_method"], observed=True
    ):
        frame = frame.sort_values("round")
        rows.append(
            {
                "dataset": dataset,
                "seed": int(seed),
                "method": method,
                "aligned_total_payment": float(frame["round_payment_aligned"].sum()),
                "logged_total_payment": float(frame["round_payment"].sum()),
                "aligned_platform_utility": float(frame["platform_utility_aligned"].sum()),
                "logged_platform_utility": float(frame["platform_utility"].sum()),
                "payment_alignment_delta": float(
                    frame["round_payment_aligned"].sum() - frame["round_payment"].sum()
                ),
                "final_accuracy": float(frame.iloc[-1]["accuracy"]),
                "best_accuracy": float(frame["accuracy"].max()),
            }
        )
    result = pd.DataFrame(rows)
    result["method"] = pd.Categorical(result["method"], METHOD_ORDER, ordered=True)
    return result.sort_values(["dataset", "seed", "method"]).reset_index(drop=True)


def build_dicfl_diagnostics(global_df: pd.DataFrame, client_df: pd.DataFrame) -> pd.DataFrame:
    g = global_df[global_df["method"] == "Fair-Incentive-FedGreen"].copy()
    c = client_df[client_df["method"] == "Fair-Incentive-FedGreen"].copy()
    rows = []
    for (dataset, seed), g_group in g.groupby(["dataset", "seed"], observed=True):
        c_group = c[(c["dataset"] == dataset) & (c["seed"] == seed)]
        selected = c_group[c_group["selected"] == 1]
        available = c_group[c_group["available"] == 1]
        eligible = c_group[c_group["eligible"] == 1]
        final_clients = (
            c_group.sort_values("round")
            .groupby(["run_id", "client_id"], as_index=False)
            .tail(1)
        )
        eligible_clients = final_clients[final_clients["eligibility_count"] > 0]
        lr_by_round = g_group.set_index("round")["learning_rate"]
        checks = {
            "rounds": len(g_group),
            "empty_rounds": int((g_group["selected_clients"] == 0).sum()),
            "stable_fill_selected": int(g_group["stability_fill_clients"].sum()),
            "fairness_bonus_abs_max": float(available["fairness_bonus"].fillna(0).abs().max()),
            "selected_ir_violations": int((selected["ir_feasible"] != 1).sum()),
            "selected_budget_violations": int((selected["budget_feasible"] != 1).sum()),
            "selected_eligibility_violations": int((selected["eligible"] != 1).sum()),
            "available_client_rounds": len(available),
            "eligible_client_rounds": len(eligible),
            "selected_client_rounds": len(selected),
            "eligibility_rate_among_available": len(eligible) / max(len(available), 1),
            "selection_rate_among_eligible": len(selected) / max(len(eligible), 1),
            "selected_p_mean": float(selected["p_i"].mean()),
            "selected_p_median": float(selected["p_i"].median()),
            "selected_p_min": float(selected["p_i"].min()),
            "selected_p_max": float(selected["p_i"].max()),
            "actual_parameter_coverage_mean": float(g_group["actual_parameter_coverage"].mean()),
            "actual_parameter_coverage_min": float(g_group["actual_parameter_coverage"].min()),
            "budget_queue_max": float(g_group["budget_queue"].max()),
            "participation_queue_mean_final": float(g_group.iloc[-1]["mean_participation_queue"]),
            "participation_queue_active_rounds": int((g_group["mean_participation_queue"] > 0).sum()),
            "client_rate_min": float(eligible_clients["eligibility_conditioned_rate"].min()),
            "client_rate_median": float(eligible_clients["eligibility_conditioned_rate"].median()),
            "client_rate_mean": float(eligible_clients["eligibility_conditioned_rate"].mean()),
            "clients_below_target_005": int(
                (eligible_clients["eligibility_conditioned_rate"] < 0.05 - 1e-12).sum()
            ),
            "learning_rate_round_50": float(lr_by_round.loc[50]),
            "learning_rate_round_51": float(lr_by_round.loc[51]),
            "learning_rate_round_75": float(lr_by_round.loc[75]),
            "learning_rate_round_76": float(lr_by_round.loc[76]),
        }
        for metric, value in checks.items():
            rows.append({"dataset": dataset, "seed": int(seed), "metric": metric, "value": value})
    return pd.DataFrame(rows)


def build_quality_report(
    package: Path,
    manifest: dict,
    summary: pd.DataFrame,
    global_df: pd.DataFrame,
    client_df: pd.DataFrame,
    configs: list[dict],
    fingerprints: list[str],
) -> pd.DataFrame:
    expected = (
        summary["dataset"].astype(str).nunique()
        * pd.to_numeric(summary["seed"], errors="coerce").nunique()
        * summary["method"].astype(str).nunique()
    )
    selected = client_df[client_df["selected"] == 1]
    fingerprint_df = pd.DataFrame(fingerprints)
    per_dataset_fingerprints = (
        fingerprint_df.groupby("dataset")["fingerprint"].nunique().to_dict()
        if not fingerprint_df.empty else {}
    )
    checks = [
        ("manifest_status_completed", manifest.get("status") == "completed", manifest.get("status")),
        ("run_count_matches_manifest", len(summary) == expected, f"observed={len(summary)}, expected={expected}"),
        ("all_runs_configured_rounds", _matches_configured_horizons(global_df, configs),
         str({_config_run_id(config): int(config["arguments"]["n_rounds"]) for config in configs})),
        ("schema_2_5_only", set(summary["schema_version"].astype(str)) == {"2.5"}, str(sorted(summary["schema_version"].astype(str).unique()))),
        ("evaluation_protocol_consistent", summary["evaluation_protocol"].nunique() == 1, str(summary["evaluation_protocol"].unique().tolist())),
        (
            "partition_fingerprint_consistent_within_dataset",
            all(count == 1 for count in per_dataset_fingerprints.values()),
            str(per_dataset_fingerprints),
        ),
        ("no_duplicate_run_round", not global_df.duplicated(["run_id", "round"]).any(), f"duplicates={int(global_df.duplicated(['run_id','round']).sum())}"),
        ("finite_accuracy", np.isfinite(global_df["accuracy"]).all(), "all finite"),
        ("carbon_decomposition", np.allclose(global_df["total_carbon"], global_df["computation_carbon"] + global_df["communication_carbon"], atol=1e-8), "round total = computation + communication"),
        ("capacity_respected", (global_df["selected_clients"] <= global_df["selection_capacity"]).all(), "selected <= capacity"),
        ("round_budget_respected", (global_df["round_payment"] <= global_df["effective_round_budget"] + 1e-8).all(), "payment <= effective budget"),
        ("selected_clients_online", (selected["available"] == 1).all(), "all selected available"),
        ("same_git_revision", len({c["git"]["revision"] for c in configs}) == 1, str(sorted({c["git"]["revision"] for c in configs}))),
        ("clean_git_worktree", all(not c["git"]["is_dirty"] for c in configs), str([c["git"]["is_dirty"] for c in configs])),
        ("declared_s2_coverage", len(summary) == expected, f"observed={len(summary)}, expected={expected}"),
    ]
    rows = []
    for name, passed, evidence in checks:
        severity = "ok" if passed else ("critical" if name == "planned_s2_coverage" else "high")
        rows.append({"check": name, "passed": bool(passed), "severity": severity, "evidence": evidence})
    return pd.DataFrame(rows)


def make_figures(
    method_summary: pd.DataFrame,
    global_df: pd.DataFrame,
    aligned_rounds: pd.DataFrame,
    output_dir: Path,
):
    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plot_global = global_df.copy()
    plot_global["display_method"] = _method_name(plot_global["method"])

    # Never join EMNIST and CIFAR-10 rows into one apparent training trajectory.
    for (dataset, seed), replicate in plot_global.groupby(["dataset", "seed"], observed=True):
        suffix = f"{_slug(dataset)}_seed{int(seed)}"
        fig, ax = plt.subplots(figsize=(8.2, 4.8))
        for method in METHOD_ORDER:
            frame = replicate[replicate["display_method"] == method].sort_values("round")
            if not frame.empty:
                ax.plot(frame["round"], frame["accuracy"], label=PLOT_LABELS.get(method, method),
                        color=COLORS[method], linewidth=1.8)
        ax.set(xlabel="Communication round", ylabel="Test accuracy", ylim=(0, 1))
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, ncol=2)
        fig.tight_layout()
        fig.savefig(figures / f"accuracy_curves_{suffix}.png", dpi=220)
        plt.close(fig)

        ordered = method_summary[(method_summary.dataset == dataset) & (method_summary.seed == seed)]
        ordered = ordered.set_index("method")
        ordered = ordered.loc[[m for m in METHOD_ORDER if m in ordered.index]].reset_index()
        labels = ordered["method"].map(lambda m: PLOT_LABELS.get(m, m)).astype(str)
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
        axes[0].barh(labels, ordered["final_accuracy"], color=[COLORS[m] for m in ordered["method"]])
        axes[0].set(xlabel="Final test accuracy", xlim=(0, 1))
        axes[0].grid(axis="x", alpha=0.2)
        axes[1].barh(labels, ordered["total_carbon"], color=[COLORS[m] for m in ordered["method"]])
        axes[1].set(xlabel="Total physical carbon (simulation units)")
        axes[1].xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:.0f}k"))
        axes[1].grid(axis="x", alpha=0.2)
        fig.tight_layout()
        fig.savefig(figures / f"accuracy_carbon_comparison_{suffix}.png", dpi=220)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6.4, 4.8))
        for _, row in ordered.iterrows():
            ax.scatter(row["total_carbon"], row["final_accuracy"], s=75, color=COLORS[row["method"]])
            ax.annotate(PLOT_LABELS.get(row["method"], row["method"]),
                        (row["total_carbon"], row["final_accuracy"]), xytext=(5, 5), textcoords="offset points", fontsize=9)
        ax.set(xlabel="Total physical carbon (simulation units)", ylabel="Final test accuracy")
        ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(figures / f"pareto_accuracy_carbon_{suffix}.png", dpi=220)
        plt.close(fig)

    utility_source = aligned_rounds[
        [
            "dataset",
            "seed",
            "round",
            "method",
            "display_method",
            "accuracy",
            "model_benefit",
            "carbon_cost",
            "total_carbon",
            "round_payment",
            "round_payment_aligned",
            "platform_utility",
            "platform_utility_aligned",
            "cumulative_platform_utility_aligned",
            "platform_utility_aligned_rolling_mean_5",
        ]
    ].copy()
    utility_source.to_csv(output_dir / "utility_curve_source_data.csv", index=False)

    replicate_groups = list(
        utility_source.groupby(["dataset", "seed"], sort=True, observed=True)
    )

    width_in = 183 / 25.4
    height_in = 84 / 25.4
    for (dataset, seed), replicate in replicate_groups:
        fig, axes = plt.subplots(1, 2, figsize=(width_in, height_in), sharex=True)
        for method in METHOD_ORDER:
            frame = replicate[replicate["display_method"] == method].sort_values("round")
            linewidth = 2.0 if method == "DICFL" else 1.35
            zorder = 5 if method == "DICFL" else 2
            axes[0].plot(
                frame["round"],
                frame["cumulative_platform_utility_aligned"],
                color=COLORS[method],
                linestyle=LINESTYLES[method],
                linewidth=linewidth,
                label=PLOT_LABELS.get(method, method),
                zorder=zorder,
            )
            axes[1].plot(
                frame["round"],
                frame["platform_utility_aligned_rolling_mean_5"],
                color=COLORS[method],
                linestyle=LINESTYLES[method],
                linewidth=linewidth,
                label=PLOT_LABELS.get(method, method),
                zorder=zorder,
            )
        for label, ax in zip(("a", "b"), axes):
            ax.axhline(0, color="#666666", linewidth=0.7, alpha=0.65, zorder=0)
            ax.grid(axis="y", color="#D9D9D9", linewidth=0.5, alpha=0.7)
            ax.set_xlim(float(global_df["round"].min()), float(global_df["round"].max()))
            ax.set_xlabel("Communication round")
            ax.text(-0.12, 1.03, label, transform=ax.transAxes, fontweight="bold", fontsize=8)
        axes[0].set_ylabel("Cumulative platform utility\n(payment-aligned)")
        axes[1].set_ylabel("Platform utility (5-round mean)\n(payment-aligned)")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=5,
            handlelength=2.8,
            columnspacing=1.2,
        )
        fig.text(
            0.995,
            0.01,
            f"{dataset}, seed {int(seed)}; descriptive single-seed evidence",
            ha="right",
            va="bottom",
            fontsize=6,
            color="#555555",
        )
        fig.subplots_adjust(left=0.09, right=0.985, bottom=0.18, top=0.83, wspace=0.32)
        utility_base = figures / f"platform_utility_over_rounds_payment_aligned_{_slug(dataset)}_seed{int(seed)}"
        fig.savefig(utility_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
        fig.savefig(utility_base.with_suffix(".svg"), bbox_inches="tight")
        fig.savefig(utility_base.with_suffix(".pdf"), bbox_inches="tight")
        fig.savefig(
            utility_base.with_suffix(".tiff"),
            dpi=600,
            bbox_inches="tight",
        )
        plt.close(fig)

    utility_metadata = {
        "figure": "platform_utility_over_rounds_payment_aligned",
        "core_conclusion": (
            "The five methods are compared under one platform-utility accounting "
            "ex-post rule; native baseline behavior is not re-simulated."
        ),
        "metric": "platform_utility_aligned",
        "metric_definition": (
            "round model benefit - platform_carbon_weight * round carbon cost "
            "- round payment recomputed with the DICFL transfer rule for every method"
        ),
        "panel_a": "Cumulative sum of per-round platform_utility.",
        "panel_b": "Five-round rolling mean of per-round platform_utility.",
        "replicate_definition": "dataset x mechanism x seed",
        "observed_replicates_per_method": len(replicate_groups),
        "uncertainty_interval": None,
        "inference_allowed": False,
        "source_data": "utility_curve_source_data.csv",
    }
    (output_dir / "utility_figure_metadata.json").write_text(
        json.dumps(utility_metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    caption = (
        "Payment-aligned platform utility over communication rounds. (a) Cumulative platform utility, "
        "computed as the cumulative sum of round-level model benefit minus weighted "
        "carbon cost and client payments. For all five methods, payments are recomputed "
        "using the fixed DICFL raw transfer rule as ex-post settlement, not a behavioral replay. (b) Five-round moving average "
        "of round-level platform utility. Each exported file shows one dataset-seed run for "
        "each method; no uncertainty band is shown because only one seed per dataset is available."
    )
    (output_dir / "platform_utility_figure_caption.txt").write_text(
        caption + "\n", encoding="utf-8"
    )

    single_panels = [
        (
            "platform_utility_cumulative_payment_aligned",
            "cumulative_platform_utility_aligned",
            "Cumulative platform utility\n(payment-aligned)",
        ),
        (
            "platform_utility_rolling5_payment_aligned",
            "platform_utility_aligned_rolling_mean_5",
            "Platform utility (5-round mean)\n(payment-aligned)",
        ),
    ]
    for (dataset, seed), replicate in replicate_groups:
        suffix = f"{_slug(dataset)}_seed{int(seed)}"
        for filename, y_col, y_label in single_panels:
            fig, ax = plt.subplots(figsize=(89 / 25.4, 70 / 25.4))
            for method in METHOD_ORDER:
                frame = replicate[replicate["display_method"] == method].sort_values("round")
                linewidth = 2.0 if method == "DICFL" else 1.35
                zorder = 5 if method == "DICFL" else 2
                ax.plot(
                    frame["round"],
                    frame[y_col],
                    color=COLORS[method],
                    linestyle=LINESTYLES[method],
                    linewidth=linewidth,
                    label=PLOT_LABELS.get(method, method),
                    zorder=zorder,
                )
            ax.axhline(0, color="#666666", linewidth=0.7, alpha=0.65, zorder=0)
            ax.grid(axis="y", color="#D9D9D9", linewidth=0.5, alpha=0.7)
            ax.set_xlim(float(global_df["round"].min()), float(global_df["round"].max()))
            ax.set_xlabel("Communication round")
            ax.set_ylabel(y_label)
            ax.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, 1.24),
                ncol=3,
                handlelength=2.4,
                columnspacing=1.0,
            )
            fig.subplots_adjust(left=0.18, right=0.98, bottom=0.16, top=0.76)
            panel_base = figures / f"{filename}_{suffix}"
            fig.savefig(panel_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
            fig.savefig(panel_base.with_suffix(".svg"), bbox_inches="tight")
            fig.savefig(panel_base.with_suffix(".pdf"), bbox_inches="tight")
            fig.savefig(panel_base.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--payment_source", choices=["client", "round"], default="client",
                        help="client: strict full audit; round: explicit utility reconstruction from verified global logs, without client diagnostics")
    args = parser.parse_args()
    package = Path(args.package).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    summary, global_df, client_df, configs, fingerprints = _read_runs(
        package, payment_source=args.payment_source, dataset=args.dataset, seed=args.seed)
    if args.dataset is not None:
        summary = summary[summary["dataset"].astype(str) == str(args.dataset)].copy()
        global_df = global_df[global_df["dataset"].astype(str) == str(args.dataset)].copy()
        client_df = client_df[client_df["dataset"].astype(str) == str(args.dataset)].copy()
        fingerprints = [
            item for item in fingerprints
            if str(item.get("dataset")) == str(args.dataset)
        ]
    if args.seed is not None:
        summary = summary[pd.to_numeric(summary["seed"], errors="coerce") == args.seed].copy()
        global_df = global_df[pd.to_numeric(global_df["seed"], errors="coerce") == args.seed].copy()
        client_df = client_df[pd.to_numeric(client_df["seed"], errors="coerce") == args.seed].copy()
        fingerprints = [
            item for item in fingerprints
            if int(item.get("seed")) == args.seed
        ]
    if summary.empty:
        raise RuntimeError("No runs remain after applying --dataset/--seed filters")
    global RUN_CONFIG_BY_ID
    RUN_CONFIG_BY_ID = {
        run_id: config
        for config in configs
        for run_id in [_config_run_id(config)]
        if run_id is not None
    }
    method_summary = build_method_summary(summary, global_df)
    aligned_rounds = build_payment_aligned_utility_rounds(global_df, client_df, payment_source=args.payment_source)
    aligned_summary = build_aligned_utility_summary(aligned_rounds)
    pairwise = build_pairwise_descriptive(method_summary)
    diagnostics = (build_dicfl_diagnostics(global_df, client_df) if args.payment_source == "client"
                   else pd.DataFrame([{"metric": "client_audit", "value": "not_performed_round_reconstruction"}]))
    quality = build_quality_report(package, manifest, summary, global_df, client_df, configs, fingerprints)
    if args.payment_source == "round":
        mask = quality["check"].eq("selected_clients_online")
        quality["passed"] = quality["passed"].astype("boolean")
        quality.loc[mask, ["passed", "severity", "evidence"]] = [None, "not_evaluated", "Client records not loaded in round reconstruction mode"]
    method_summary.to_csv(output_dir / "method_summary.csv", index=False)
    aligned_summary.to_csv(output_dir / "payment_aligned_utility_summary.csv", index=False)
    pairwise.to_csv(output_dir / "dicfl_pairwise_descriptive.csv", index=False)
    diagnostics.to_csv(output_dir / "dicfl_diagnostics.csv", index=False)
    quality.to_csv(output_dir / "data_quality_report.csv", index=False)
    make_figures(method_summary, global_df, aligned_rounds, output_dir)
    observed_datasets = sorted(summary["dataset"].astype(str).unique().tolist())
    observed_seeds = sorted(pd.to_numeric(summary["seed"], errors="coerce").dropna().astype(int).unique().tolist())
    observed_mechanisms = sorted(summary["method"].astype(str).unique().tolist())
    planned_runs = len(observed_datasets) * len(observed_seeds) * len(observed_mechanisms)
    metadata = {
        "source_package": str(package),
        "payment_source": args.payment_source,
        "client_audit_performed": args.payment_source == "client",
        "settlement_scope": "Ex-post fixed raw transfer on native trajectories; not a replay of baseline incentive-compatible behavior",
        "declared_datasets": manifest["datasets"],
        "declared_seeds": manifest["seeds"],
        "declared_mechanisms": manifest["mechanisms"],
        "analysis_datasets": observed_datasets,
        "analysis_seeds": observed_seeds,
        "analysis_mechanisms": observed_mechanisms,
        "observed_runs": len(summary),
        "planned_s2_runs": planned_runs,
        "schema_versions": sorted(summary["schema_version"].astype(str).unique()),
        "evaluation_protocols": sorted(summary["evaluation_protocol"].unique()),
        "git_revisions": sorted({c["git"]["revision"] for c in configs}),
        "git_dirty": any(c["git"]["is_dirty"] for c in configs),
        "inference_allowed": False,
        "inference_blocker": "Only one formal seed is present for each analysed dataset.",
    }
    (output_dir / "analysis_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
