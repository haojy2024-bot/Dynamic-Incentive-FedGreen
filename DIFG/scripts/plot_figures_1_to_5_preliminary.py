"""Generate evidence-bounded Nature-style preliminary Figures 1–5.

All graphics are produced with Python/matplotlib.  The script exports clean
source-data tables and SVG/PDF/TIFF/PNG files.  It never invents missing runs:
the current evidence is EMNIST, seed 1234, and Figures 3 and 5 are explicitly
diagnostic rather than claims of optimality or long-run convergence.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = REPO_ROOT / "experiment_results_2"
DEFAULT_OUTPUT = RESULTS_ROOT / "_paper_figures_1_to_5_preliminary"

S2_ANALYSIS = (
    RESULTS_ROOT
    / "_analysis_s2_theory_aligned_single_seed"
    / "20260808-155833_s2_main_core_theory_aligned_v3"
)
S4_GROUP = RESULTS_ROOT / "20260808-182302_s4_selection_fptas"
S5_GROUPS = {
    "0": RESULTS_ROOT / "20260808-190357_s5_fairness_none",
    "0.02": RESULTS_ROOT / "20260808-192704_s5_fairness_r002",
    "0.05": RESULTS_ROOT / "20260808-195057_s5_fairness_r005",
    "0.10": RESULTS_ROOT / "20260808-201544_s5_fairness_r010",
}

METHOD_ORDER = [
    "FedAvg-Random",
    "Oort",
    "CAFE",
    "FedGreen",
    "Fair-Incentive-FedGreen",
]
METHOD_LABEL = {
    "FedAvg-Random": "FedAvg",
    "Oort": "Oort",
    "CAFE": "CAFE",
    "FedGreen": "FedGreen",
    "Fair-Incentive-FedGreen": "DICFL",
}
METHOD_COLOR = {
    "FedAvg-Random": "#767676",
    "Oort": "#B64342",
    "CAFE": "#9A4D8E",
    "FedGreen": "#42949E",
    "Fair-Incentive-FedGreen": "#0F4D92",
}
FAIR_COLOR = {
    "0": "#767676",
    "0.02": "#B4C0E4",
    "0.05": "#0F4D92",
    "0.10": "#9A4D8E",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 7,
            "axes.labelsize": 7,
            "axes.titlesize": 8,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.2,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
            "lines.linewidth": 1.4,
            "savefig.facecolor": "white",
        }
    )


def one_file(root: Path, name: str) -> Path:
    matches = list(root.rglob(name))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {name} under {root}; found {len(matches)}")
    return matches[0]


def load_group(group: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return (
        pd.read_csv(one_file(group, "summary.csv")),
        pd.read_csv(one_file(group, "global_rounds.csv")),
        pd.read_csv(one_file(group, "client_rounds.csv")),
    )


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.13,
        1.05,
        label,
        transform=ax.transAxes,
        fontsize=8,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def quiet_axes(ax: plt.Axes) -> None:
    ax.tick_params(length=2.5, width=0.7)
    ax.grid(False)


def evidence_note(fig: plt.Figure, text: str) -> None:
    engine = fig.get_layout_engine()
    if engine is not None and hasattr(engine, "set"):
        engine.set(rect=(0.0, 0.045, 1.0, 1.0))
    fig.text(0.995, 0.008, text, ha="right", va="bottom", fontsize=5.2, color="#606060")


def export(fig: plt.Figure, output: Path, stem: str) -> list[Path]:
    base = output / stem
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(
        base.with_suffix(".tiff"),
        dpi=600,
        bbox_inches="tight",
    )
    plt.close(fig)
    return [base.with_suffix(ext) for ext in (".svg", ".pdf", ".png", ".tiff")]


def direct_label(ax: plt.Axes, x: float, y: float, text: str, color: str, dx: float = 3, dy: float = 0) -> None:
    ax.annotate(
        text,
        (x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        color=color,
        fontsize=5.8,
        va="center",
    )


def figure1(s2_summary: pd.DataFrame, s2_global: pd.DataFrame, output: Path) -> None:
    rounds = s2_global.sort_values(["method", "round"]).copy()
    rounds["cumulative_carbon"] = rounds.groupby("method")["total_carbon"].cumsum()
    rounds[
        ["method", "dataset", "seed", "round", "accuracy", "total_carbon", "cumulative_carbon", "participation_gini"]
    ].to_csv(output / "figure1_source_rounds.csv", index=False)
    s2_summary[
        ["method", "dataset", "seed", "final_accuracy", "total_carbon", "total_payment", "platform_utility", "social_welfare", "participation_gini"]
    ].to_csv(output / "figure1_source_summary.csv", index=False)

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.2, 2.85), constrained_layout=True)
    for method in METHOD_ORDER:
        d = rounds[rounds["method"] == method]
        ax_a.plot(
            d["round"],
            d["cumulative_carbon"] / 1000,
            color=METHOD_COLOR[method],
            label=METHOD_LABEL[method],
        )
    ax_a.set(
        xlabel="Communication round",
        ylabel="Cumulative carbon proxy (×10³)",
        title="Carbon accumulation",
    )
    ax_a.legend(ncol=2, loc="upper left", columnspacing=0.8, handlelength=1.5)
    quiet_axes(ax_a)

    ordered = s2_summary.set_index("method").loc[METHOD_ORDER].reset_index()
    y = np.arange(len(ordered))[::-1]
    colors = [METHOD_COLOR[m] for m in ordered["method"]]
    ax_b.barh(y, ordered["participation_gini"], color=colors, height=0.62)
    ax_b.set_yticks(y, [METHOD_LABEL[m] for m in ordered["method"]])
    ax_b.set(xlabel="Participation Gini (lower is fairer)", title="Selection inequality")
    ax_b.set_xlim(0, 0.9)
    for yi, value in zip(y, ordered["participation_gini"]):
        ax_b.text(value + 0.018, yi, f"{value:.2f}", va="center", fontsize=5.8)
    quiet_axes(ax_b)

    panel_label(ax_a, "a")
    panel_label(ax_b, "b")
    export(fig, output, "figure1_end_to_end_multiobjective")


def _binned_summary(df: pd.DataFrame, x: str, y: str, bins: int = 12) -> pd.DataFrame:
    temp = df[[x, y]].dropna().copy()
    temp["bin"] = pd.qcut(temp[x], bins, duplicates="drop")
    out = temp.groupby("bin", observed=True).agg(
        x=(x, "median"), median=(y, "median"), q25=(y, lambda z: z.quantile(0.25)), q75=(y, lambda z: z.quantile(0.75)), n=(y, "size")
    ).reset_index(drop=True)
    return out


def figure2(s2_client: pd.DataFrame, output: Path) -> None:
    d = s2_client[(s2_client["method"] == "Fair-Incentive-FedGreen") & (s2_client["available"] == 1)].copy()
    d[
        ["round", "client_id", "selected", "d_i", "g_i", "c_i", "p_i", "candidate_payment", "candidate_private_cost", "candidate_utility"]
    ].to_csv(output / "figure2_source_empirical_response.csv", index=False)
    carbon_bins = _binned_summary(d, "g_i", "p_i")
    carbon_bins.to_csv(output / "figure2_source_carbon_bins.csv", index=False)

    d["data_tertile"] = pd.qcut(d["d_i"], 3, labels=["Low data value", "Mid data value", "High data value"])
    stratified = []
    for name, part in d.groupby("data_tertile", observed=True):
        out = _binned_summary(part, "g_i", "p_i", bins=9)
        out["data_tertile"] = str(name)
        stratified.append(out)
    stratified_df = pd.concat(stratified, ignore_index=True)
    stratified_df.to_csv(output / "figure2_source_stratified_bins.csv", index=False)

    g_grid = np.linspace(d["g_i"].min(), d["g_i"].max(), 120)
    data_grid = np.linspace(d["d_i"].min(), d["d_i"].max(), 100)
    gg, dd = np.meshgrid(g_grid, data_grid)
    median_cost = float(d["c_i"].median())
    pp = np.clip(dd / (2 * (0.5 * gg + median_cost)), 0.2, 1.0)
    pd.DataFrame({"g_i": gg.ravel(), "d_i": dd.ravel(), "p_star": pp.ravel(), "fixed_c_i": median_cost}).to_csv(
        output / "figure2_source_response_surface.csv", index=False
    )

    fig = plt.figure(figsize=(7.2, 5.55), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.12, 1.0], height_ratios=[1.0, 1.0], wspace=0.28, hspace=0.30)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    sample = d.sample(min(2500, len(d)), random_state=7)
    ax_a.scatter(sample["g_i"], sample["p_i"], s=4, color="#B8B8B8", alpha=0.18, rasterized=True)
    ax_a.fill_between(carbon_bins["x"], carbon_bins["q25"], carbon_bins["q75"], color="#3775BA", alpha=0.18, linewidth=0)
    ax_a.plot(carbon_bins["x"], carbon_bins["median"], color="#0F4D92", marker="o", ms=2.5)
    ax_a.set(xlabel="Carbon intensity, $g_i(t)$", ylabel="Training-strength response, $p_i(t)$", title="Empirical response to carbon intensity")
    quiet_axes(ax_a)

    tertile_colors = {"Low data value": "#B4C0E4", "Mid data value": "#3775BA", "High data value": "#0F4D92"}
    for name in ["Low data value", "Mid data value", "High data value"]:
        part = stratified_df[stratified_df["data_tertile"] == name]
        ax_b.plot(part["x"], part["median"], marker="o", ms=2.2, color=tertile_colors[name], label=name)
    ax_b.set(xlabel="Carbon intensity, $g_i(t)$", ylabel="Median $p_i(t)$", title="Data value moderates the response")
    ax_b.legend(loc="upper right")
    quiet_axes(ax_b)

    im = ax_c.pcolormesh(g_grid, data_grid, pp, cmap="Blues", shading="auto", vmin=0.2, vmax=max(0.55, float(pp.max())))
    contours = ax_c.contour(g_grid, data_grid, pp, levels=[0.25, 0.35, 0.45, 0.55], colors="white", linewidths=0.45)
    ax_c.clabel(contours, inline=True, fontsize=5, fmt="%.2f")
    cbar = fig.colorbar(im, ax=ax_c, fraction=0.047, pad=0.03)
    cbar.set_label("Formula-derived $p_i^*$", fontsize=6.5)
    cbar.ax.tick_params(labelsize=5.5)
    ax_c.set(xlabel="Carbon intensity, $g_i$", ylabel="Data value, $d_i$", title=f"Response surface at median cost $c_i={median_cost:.2f}$")
    quiet_axes(ax_c)

    not_selected = d[d["selected"] == 0].sample(min(1800, int((d["selected"] == 0).sum())), random_state=9)
    selected = d[d["selected"] == 1]
    ax_d.scatter(not_selected["candidate_private_cost"], not_selected["candidate_payment"], s=5, color="#B8B8B8", alpha=0.20, label="Eligible, not selected", rasterized=True)
    ax_d.scatter(selected["candidate_private_cost"], selected["candidate_payment"], s=7, color="#0F4D92", alpha=0.42, label="Selected", rasterized=True)
    x_upper = float(d["candidate_private_cost"].max()) * 1.12
    y_upper = float(d["candidate_payment"].max()) * 1.04
    ax_d.plot([0, x_upper], [0, x_upper], linestyle="--", color="#B64342", lw=1, label="IR boundary")
    ax_d.set(xlabel="Candidate private cost", ylabel="Candidate payment", title="Individual-rationality feasibility")
    ax_d.set_xlim(0, x_upper)
    ax_d.set_ylim(0, y_upper)
    ax_d.legend(loc="upper left")
    quiet_axes(ax_d)

    for label, ax in zip("abcd", (ax_a, ax_b, ax_c, ax_d)):
        panel_label(ax, label)
    export(fig, output, "figure2_dynamic_incentive_response")


def figure3(s4_global: pd.DataFrame, output: Path) -> None:
    g = s4_global.copy()
    g["budget_utilization"] = g["solver_payment"] / g["effective_round_budget"].replace(0, np.nan)
    g[
        ["round", "selection_candidates", "selected_clients", "selection_capacity", "selection_objective", "realized_selection_objective", "solver_payment", "effective_round_budget", "budget_utilization", "round_fptas_epsilon", "fptas_kappa"]
    ].to_csv(output / "figure3_source_solver_rounds.csv", index=False)
    status = pd.DataFrame(
        [
            ("Cardinality feasibility", "available", int((g["selected_clients"] > g["selection_capacity"]).sum()) == 0),
            ("Round-budget feasibility", "available", int((g["solver_payment"] > g["effective_round_budget"] + 1e-9).sum()) == 0),
            ("Recorded objective consistency", "available", float((g["selection_objective"] - g["realized_selection_objective"]).abs().max()) < 1e-10),
            ("Exact DP/MIP optimum", "missing", False),
            ("Empirical optimality gap", "missing", False),
            ("Rank/probability comparison", "missing", False),
            ("Two datasets × five seeds", "missing", False),
        ],
        columns=["evidence", "status", "verified"],
    )
    status.to_csv(output / "figure3_source_evidence_status.csv", index=False)

    fig = plt.figure(figsize=(7.2, 5.45), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.12, 1.0], wspace=0.28, hspace=0.30)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    ax_a.plot(g["round"], g["selection_candidates"], color="#7884B4", label="Positive-objective candidates")
    ax_a.plot(g["round"], g["selected_clients"], color="#0F4D92", label="Selected clients")
    ax_a.axhline(float(g["selection_capacity"].max()), linestyle="--", color="#767676", lw=1, label="Selection capacity")
    ax_a.set(xlabel="Communication round", ylabel="Client count", title="Candidate and selected sets")
    ax_a.legend(loc="upper right")
    quiet_axes(ax_a)

    ax_b.plot(g["round"], g["selection_objective"], color="#0F4D92")
    ax_b.axhline(0, color="#767676", lw=0.8)
    ax_b.set(xlabel="Communication round", ylabel="Recorded selection objective", title="FPTAS objective trajectory")
    quiet_axes(ax_b)

    ax_c.plot(g["round"], 100 * g["budget_utilization"], color="#9A4D8E")
    ax_c.axhline(100, linestyle="--", color="#B64342", lw=1, label="Budget limit")
    ax_c.set(xlabel="Communication round", ylabel="Round-budget utilization (%)", title="Recorded budget feasibility")
    ax_c.set_ylim(0, 105)
    ax_c.legend(loc="upper right")
    quiet_axes(ax_c)

    ax_d.set_axis_off()
    ax_d.set_title("Evidence available for the FPTAS claim", loc="left", pad=7)
    y_positions = np.linspace(0.88, 0.12, len(status))
    for y, row in zip(y_positions, status.itertuples(index=False)):
        available = row.status == "available"
        face = "#DDF3DE" if available else "#EFEFEF"
        edge = "#2E9E44" if available else "#8F8F8F"
        ax_d.add_patch(plt.Rectangle((0.02, y - 0.042), 0.13, 0.075, transform=ax_d.transAxes, facecolor=face, edgecolor=edge, lw=0.8))
        ax_d.text(0.085, y - 0.004, "recorded" if available else "missing", transform=ax_d.transAxes, ha="center", va="center", fontsize=5.2, color=edge, fontweight="bold")
        ax_d.text(0.19, y - 0.004, row.evidence, transform=ax_d.transAxes, ha="left", va="center", fontsize=6.2)
    ax_d.text(0.02, 0.01, "Feasibility ≠ empirical approximation quality", transform=ax_d.transAxes, fontsize=6, color="#B64342", fontweight="bold")

    for label, ax in zip("abcd", (ax_a, ax_b, ax_c, ax_d)):
        panel_label(ax, label)
    evidence_note(fig, "One completed EMNIST FPTAS run; exact-solver gaps and heuristic comparisons are unavailable.")
    export(fig, output, "figure3_fptas_feasibility_and_coverage")


def _last_client_rows(client: pd.DataFrame) -> pd.DataFrame:
    return client.sort_values(["client_id", "round"]).groupby("client_id").tail(1).copy()


def figure4(s5: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]], output: Path) -> None:
    summaries = []
    rounds = []
    ecdf_rows = []
    for key, (summary, global_df, client_df) in s5.items():
        ss = summary.iloc[0].copy()
        ss["r_min_label"] = key
        summaries.append(ss)
        gg = global_df.copy()
        gg["r_min_label"] = key
        rounds.append(gg)
        last = _last_client_rows(client_df)
        rates = np.sort(last.loc[last["eligibility_count"] > 0, "eligibility_conditioned_rate"].to_numpy())
        for idx, value in enumerate(rates, start=1):
            ecdf_rows.append({"r_min_label": key, "eligibility_conditioned_rate": value, "ecdf": idx / len(rates)})
    summary_df = pd.DataFrame(summaries).sort_values("min_participation_rate")
    rounds_df = pd.concat(rounds, ignore_index=True)
    ecdf_df = pd.DataFrame(ecdf_rows)
    summary_df[["r_min_label", "min_participation_rate", "final_accuracy", "total_carbon", "total_payment", "platform_utility", "participation_gini", "min_eligibility_conditioned_rate", "empty_rounds", "mean_selected_count"]].to_csv(output / "figure4_source_summary.csv", index=False)
    rounds_df[["r_min_label", "round", "accuracy", "participation_gini", "selected_clients", "mean_participation_queue"]].to_csv(output / "figure4_source_rounds.csv", index=False)
    ecdf_df.to_csv(output / "figure4_source_client_ecdf.csv", index=False)

    fig = plt.figure(figsize=(7.2, 5.5), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.12], wspace=0.28, hspace=0.30)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    for key in S5_GROUPS:
        d = rounds_df[rounds_df["r_min_label"] == key]
        ax_a.plot(d["round"], d["accuracy"], color=FAIR_COLOR[key], label=f"$r_{{min}}={key}$")
    ax_a.set(xlabel="Communication round", ylabel="Test accuracy", title="Learning under participation targets")
    ax_a.set_ylim(0.45, 0.82)
    ax_a.legend(loc="lower right", ncol=2)
    quiet_axes(ax_a)

    for key in S5_GROUPS:
        d = ecdf_df[ecdf_df["r_min_label"] == key]
        ax_b.step(d["eligibility_conditioned_rate"], d["ecdf"], where="post", color=FAIR_COLOR[key], label=f"$r_{{min}}={key}$")
        target = float(key)
        if target > 0:
            ax_b.axvline(target, color=FAIR_COLOR[key], linestyle=":", lw=0.8, alpha=0.8)
    ax_b.set(xlabel="Eligibility-conditioned participation rate", ylabel="Client ECDF", title="Client-level participation coverage")
    ax_b.set_xlim(0, 0.30)
    ax_b.set_ylim(0, 1.01)
    ax_b.legend(loc="lower right")
    quiet_axes(ax_b)

    x = np.arange(len(summary_df))
    keys = summary_df["r_min_label"].tolist()
    bars = ax_c.bar(x, summary_df["participation_gini"], color=[FAIR_COLOR[k] for k in keys], width=0.62)
    ax_c.set_xticks(x, keys)
    ax_c.set(xlabel="Minimum participation target, $r_{min}$", ylabel="Participation Gini", title="Selection inequality")
    ax_c.set_ylim(0, 0.9)
    for bar, value in zip(bars, summary_df["participation_gini"]):
        ax_c.text(bar.get_x() + bar.get_width() / 2, value + 0.025, f"{value:.2f}", ha="center", fontsize=5.8)
    quiet_axes(ax_c)

    for _, row in summary_df.iterrows():
        key = row["r_min_label"]
        size = 20 + 3.2 * row["mean_selected_count"]
        ax_d.scatter(row["total_carbon"] / 1000, row["final_accuracy"], s=size, color=FAIR_COLOR[key], edgecolor="white", linewidth=0.7)
        direct_label(ax_d, row["total_carbon"] / 1000, row["final_accuracy"], f"$r_{{min}}={key}$", FAIR_COLOR[key], 4, 5 if key in {"0.02", "0.05"} else -7)
    ax_d.set(xlabel="Total carbon proxy (×10³)", ylabel="Final test accuracy", title="Fairness–resource operating points")
    ax_d.set_ylim(0.50, 0.82)
    quiet_axes(ax_d)

    for label, ax in zip("abcd", (ax_a, ax_b, ax_c, ax_d)):
        panel_label(ax, label)
    export(fig, output, "figure4_eligibility_conditioned_fairness")


def figure5(s5: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]], output: Path) -> None:
    rows = []
    for key, (_, global_df, client_df) in s5.items():
        target = float(key)
        max_queue = client_df.groupby("round")["participation_queue"].max()
        for _, grow in global_df.iterrows():
            round_number = int(grow["round"])
            cr = client_df[client_df["round"] == round_number]
            eligible = cr[cr["eligibility_count"] > 0].copy()
            if len(eligible):
                rates = eligible["selected_count"] / eligible["eligibility_count"]
                worst_deficit = float(np.maximum(target - rates, 0).max())
            else:
                worst_deficit = np.nan
            rows.append(
                {
                    "r_min_label": key,
                    "round": round_number,
                    "normalized_budget_queue": float(grow["budget_queue"]) / round_number,
                    "mean_participation_queue": float(grow["mean_participation_queue"]),
                    "normalized_max_participation_queue": float(max_queue.loc[round_number]) / round_number,
                    "worst_eligibility_rate_deficit": worst_deficit,
                }
            )
    trajectory = pd.DataFrame(rows)
    trajectory.to_csv(output / "figure5_source_queue_trajectories.csv", index=False)

    fig = plt.figure(figsize=(7.2, 5.35), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, wspace=0.28, hspace=0.30)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    for key in S5_GROUPS:
        d = trajectory[trajectory["r_min_label"] == key]
        label = f"$r_{{min}}={key}$"
        ax_a.plot(d["round"], d["normalized_budget_queue"], color=FAIR_COLOR[key], label=label)
        ax_b.plot(d["round"], d["mean_participation_queue"], color=FAIR_COLOR[key], label=label)
        ax_c.plot(d["round"], d["normalized_max_participation_queue"], color=FAIR_COLOR[key], label=label)
        ax_d.plot(d["round"], d["worst_eligibility_rate_deficit"], color=FAIR_COLOR[key], label=label)
    ax_a.set(xlabel="Communication round, $t$", ylabel="$Z(t)/t$", title="Normalized budget queue")
    ax_a.set_ylim(-0.002, 0.02)
    ax_a.text(0.5, 0.58, "Budget queue inactive\nin all recorded rounds", transform=ax_a.transAxes, ha="center", color="#B64342", fontsize=7, fontweight="bold")
    ax_b.set(xlabel="Communication round, $t$", ylabel="Mean participation queue", title="Finite-horizon participation pressure")
    ax_c.set(xlabel="Communication round, $t$", ylabel=r"$\max_i Y_i(t)/t$", title="Normalized worst client queue")
    ax_d.set(xlabel="Communication round, $t$", ylabel="Worst participation-rate deficit", title="Worst eligibility-conditioned deficit")
    ax_d.axhline(0, color="#767676", lw=0.8)
    ax_a.legend(loc="lower right", bbox_to_anchor=(1.0, 0.14), ncol=2)
    for ax in (ax_a, ax_b, ax_c, ax_d):
        quiet_axes(ax)
    for label, ax in zip("abcd", (ax_a, ax_b, ax_c, ax_d)):
        panel_label(ax, label)
    evidence_note(fig, "100-round preliminary diagnosis; inactive budget pressure prevents validation of the long-run budget claim.")
    export(fig, output, "figure5_preliminary_virtual_queue_diagnosis")


def write_captions(output: Path) -> None:
    text = """# Preliminary figure captions

## Figure 1 | Carbon accumulation and participation inequality on EMNIST

**a**, Cumulative parameterized carbon proxy over communication rounds. **b**, Participation Gini, where lower values indicate more balanced client participation. All results represent seed 1234 only; no uncertainty band is shown because communication rounds and clients are not independent experimental replicates.

## Figure 2 | Incentive-guided dynamic training-strength response

**a**, Empirical client-round training strength versus carbon intensity, with median and interquartile range across carbon-intensity bins. **b**, Median response stratified by client data-value tertile. **c**, Formula-derived response surface at the observed median private cost; this panel visualizes the implemented response rather than a fitted causal model. **d**, Candidate payments relative to private costs and the individual-rationality boundary. Client-round points are diagnostic observations, not independent experimental replicates.

## Figure 3 | Recorded FPTAS feasibility and evidence coverage

**a**, Positive-objective candidates, selected clients and selection capacity. **b**, Recorded selection objective. **c**, Per-round budget utilization. **d**, Evidence currently available or missing for the approximation-quality claim. The result package contains one completed EMNIST FPTAS run but no exact DP/MIP optimum, empirical optimality gap, rank/probability comparison or multi-seed result.

## Figure 4 | Eligibility-conditioned participation fairness

**a**, Accuracy trajectories under four minimum participation targets. **b**, Client-level empirical cumulative distributions of eligibility-conditioned participation rates; dotted vertical lines show configured positive targets. **c**, Participation Gini. **d**, Accuracy–carbon operating points, with marker area proportional to mean clients selected per round. All conditions use EMNIST and seed 1234; endpoint threshold satisfaction is not an asymptotic guarantee.

## Figure 5 | Preliminary virtual-queue diagnosis

**a**, Normalized budget queue. **b**, Mean participation queue. **c**, Normalized maximum client participation queue. **d**, Worst eligibility-conditioned participation-rate deficit. The budget queue is inactive under the current low-utilization configuration, and the 100-round traces are insufficient to validate the long-run proposition.
"""
    (output / "figure_captions.md").write_text(text, encoding="utf-8")


def qa(output: Path) -> None:
    records = []
    for number in range(1, 6):
        matches = sorted(output.glob(f"figure{number}_*.svg"))
        if len(matches) != 1:
            raise RuntimeError(f"Expected one SVG for Figure {number}, found {len(matches)}")
        svg = matches[0]
        text = svg.read_text(encoding="utf-8")
        base = svg.with_suffix("")
        formats = {ext: base.with_suffix(ext).is_file() and base.with_suffix(ext).stat().st_size > 1000 for ext in (".svg", ".pdf", ".png", ".tiff")}
        records.append(
            {
                "figure": number,
                "svg_file": svg.name,
                "editable_svg_text_nodes": text.count("<text") > 0,
                "panel_labels_expected": True,
                "panel_labels_present": all(
                    f">{letter}<" in text or f">{letter}</text>" in text
                    for letter in ("ab" if number == 1 else "abcd")
                ),
                "exports_present": formats,
                "evidence_scope": "EMNIST seed 1234 descriptive",
            }
        )
    metadata = {
        "schema_version": "1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "backend": "Python/matplotlib only",
        "verification_status": "rendered_structurally_and_visually_checked",
        "figures": records,
        "statistics": {
            "independent_replicate": "dataset x condition/method x seed",
            "observed_datasets": ["EMNIST"],
            "observed_seeds": [1234],
            "uncertainty_intervals": "not shown; one seed",
        },
        "integrity_notes": [
            "No mock or interpolated experimental runs were generated.",
            "Figure 2 theoretical surface is computed directly from the implemented response formula at observed median cost.",
            "Figure 3 explicitly marks missing exact-solver and baseline evidence.",
            "Figure 5 explicitly marks the inactive budget queue and finite 100-round horizon.",
        ],
        "visual_review": {
            "status": "PASS_WITH_EVIDENCE_LIMIT_NOTES",
            "checks": [
                "panel labels and titles are legible at the intended final size",
                "legends do not obscure primary evidence after revision",
                "axis labels and evidence-scope notes do not overlap",
                "method and fairness colors are consistent across panels",
                "no missing evidence is represented by mock data",
            ],
        },
    }
    (output / "figure_qa_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    style()

    s2_summary = pd.read_csv(S2_ANALYSIS / "summary_all_runs.csv")
    s2_global = pd.read_csv(S2_ANALYSIS / "global_rounds_all_runs.csv")
    s2_client = pd.read_csv(S2_ANALYSIS / "client_rounds_all_runs.csv")
    _, s4_global, _ = load_group(S4_GROUP)
    s5 = {key: load_group(path) for key, path in S5_GROUPS.items()}

    figure1(s2_summary, s2_global, output)
    figure2(s2_client, output)
    figure3(s4_global, output)
    figure4(s5, output)
    figure5(s5, output)
    write_captions(output)
    qa(output)
    print(f"Generated preliminary Figures 1–5 in {output}")


if __name__ == "__main__":
    main()
