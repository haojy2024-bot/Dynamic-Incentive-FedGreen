#!/usr/bin/env python3
"""Analyze the three S8 DICFL mechanism-diagnostic result packages."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd


BATCHES = {
    "FPTAS-core": "20260806-183206_s8_diag_fptas_core_clean",
    "Queue-only": "20260806-185556_s8_diag_queue_only_clean",
    "Stable": "20260806-192118_s8_diag_stable_clean",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_root", required=True, type=Path)
    parser.add_argument("--output_dir", required=True, type=Path)
    return parser.parse_args()


def load_runs(results_root: Path):
    runs = {}
    for method, batch_name in BATCHES.items():
        batch_dir = results_root / batch_name
        if not batch_dir.is_dir():
            raise FileNotFoundError(batch_dir)
        index = pd.read_csv(batch_dir / "index.csv")
        if len(index) != 1:
            raise ValueError(f"{batch_name}: expected one run, found {len(index)}")
        row = index.iloc[0]
        run_dir = batch_dir / Path(row["run_key"])
        with (run_dir / "run_config.json").open(encoding="utf-8") as handle:
            config = json.load(handle)
        with (batch_dir / "manifest.json").open(encoding="utf-8") as handle:
            manifest = json.load(handle)
        runs[method] = {
            "batch_dir": batch_dir,
            "run_dir": run_dir,
            "manifest": manifest,
            "config": config,
            "global": pd.read_csv(run_dir / "global_rounds.csv"),
            "client": pd.read_csv(run_dir / "client_rounds.csv"),
            "summary": pd.read_csv(run_dir / "summary.csv").iloc[0],
        }
    return runs


def safe_float(value):
    return float(value) if pd.notna(value) else None


def build_metrics(runs):
    summary_rows = []
    round_rows = []
    for method, run in runs.items():
        global_df = run["global"]
        client_df = run["client"]
        summary = run["summary"]
        available = client_df[client_df["available"] == 1]
        selected = client_df[client_df["selected"] == 1]
        summary_rows.append({
            "method": method,
            "final_accuracy": safe_float(summary["final_accuracy"]),
            "total_model_benefit": global_df["model_benefit"].sum(),
            "total_carbon": global_df["total_carbon"].sum(),
            "total_carbon_cost": global_df["carbon_cost"].sum(),
            "total_payment": global_df["round_payment"].sum(),
            "platform_utility": global_df["platform_utility"].sum(),
            "social_welfare": global_df["social_welfare"].sum(),
            "selected_client_utility": selected["candidate_utility"].sum(),
            "empty_rounds": int((global_df["selected_clients"] == 0).sum()),
            "mean_selected_clients": global_df["selected_clients"].mean(),
            "min_selected_clients": int(global_df["selected_clients"].min()),
            "mean_max_p": global_df["max_selected_p"].mean(),
            "mean_parameter_coverage": global_df["actual_parameter_coverage"].mean(),
            "total_contribution": global_df["round_contribution"].sum(),
            "budget_queue_active_rate": (global_df["budget_queue_after"] > 1e-12).mean(),
            "mean_budget_utilization": (
                global_df["round_payment"]
                / global_df["effective_round_budget"].replace(0, np.nan)
            ).mean(),
            "ir_rejection_rate": 1.0 - available["ir_feasible"].mean(),
            "individual_budget_rejection_rate": 1.0 - available["budget_feasible"].mean(),
            "positive_objective_candidate_rate": available["positive_objective"].mean(),
            "stability_fill_count": int(global_df["stability_fill_clients"].sum()),
            "coverage_anchor_rounds": int(global_df["coverage_anchor_client_id"].notna().sum()),
            "negative_realized_objective_rounds": int(
                (global_df["realized_selection_objective"] < -1e-12).sum()
            ),
            "realized_minus_core_objective": (
                global_df["realized_selection_objective"]
                - global_df["core_selection_objective"]
            ).sum(),
            "participation_gini": safe_float(summary["participation_gini"]),
            "min_availability_conditioned_rate": safe_float(
                summary["min_availability_conditioned_rate"]
            ),
            "final_mean_participation_queue": safe_float(
                summary["final_mean_participation_queue"]
            ),
            "selection_objective_platform_utility_spearman": (
                global_df["selection_objective"].rank().corr(
                    global_df["platform_utility"].rank()
                )
            ),
            "coverage_accuracy_gain_spearman": (
                global_df["actual_parameter_coverage"].rank().corr(
                    global_df["accuracy"].diff().fillna(0).rank()
                )
            ),
        })
        for row in global_df.itertuples(index=False):
            round_rows.append({
                "method": method,
                "round": int(row.round),
                "accuracy": float(row.accuracy),
                "selected_clients": int(row.selected_clients),
                "parameter_coverage": float(row.actual_parameter_coverage),
                "platform_utility": float(row.platform_utility),
                "model_benefit": float(row.model_benefit),
                "payment": float(row.round_payment),
                "carbon_cost": float(row.carbon_cost),
                "selection_objective": float(row.selection_objective),
                "realized_selection_objective": float(row.realized_selection_objective),
            })
    return pd.DataFrame(summary_rows), pd.DataFrame(round_rows)


def build_pairwise(runs):
    labels = list(runs)
    rows = []
    for idx, left in enumerate(labels):
        for right in labels[idx + 1:]:
            left_global = runs[left]["global"]
            right_global = runs[right]["global"]
            left_client = runs[left]["client"]
            right_client = runs[right]["client"]
            jaccards = []
            availability_equal = []
            for round_idx in range(1, 101):
                left_selected = set(left_client.loc[
                    (left_client["round"] == round_idx) & (left_client["selected"] == 1),
                    "client_id",
                ])
                right_selected = set(right_client.loc[
                    (right_client["round"] == round_idx) & (right_client["selected"] == 1),
                    "client_id",
                ])
                union = left_selected | right_selected
                jaccards.append(len(left_selected & right_selected) / len(union) if union else 1.0)
                left_available = set(left_client.loc[
                    (left_client["round"] == round_idx) & (left_client["available"] == 1),
                    "client_id",
                ])
                right_available = set(right_client.loc[
                    (right_client["round"] == round_idx) & (right_client["available"] == 1),
                    "client_id",
                ])
                availability_equal.append(left_available == right_available)
            rows.append({
                "comparison": f"{left} vs {right}",
                "final_accuracy_difference": (
                    left_global["accuracy"].iloc[-1] - right_global["accuracy"].iloc[-1]
                ),
                "mean_absolute_accuracy_curve_gap": (
                    left_global["accuracy"] - right_global["accuracy"]
                ).abs().mean(),
                "mean_selected_set_jaccard": np.mean(jaccards),
                "availability_set_equal_rate": np.mean(availability_equal),
            })
    return pd.DataFrame(rows)


def build_stable_breakdown(runs):
    clients = runs["Stable"]["client"]
    groups = {
        "Core FPTAS": clients[clients["selected_by_core_fptas"] == 1],
        "Stability fill": clients[clients["selected_by_stability_fill"] == 1],
    }
    rows = []
    for group, frame in groups.items():
        rows.append({
            "selection_component": group,
            "selections": len(frame),
            "mean_p": frame["p_i"].mean(),
            "payment": frame["candidate_payment"].sum(),
            "carbon": frame["carbon"].sum(),
            "contribution": frame["candidate_contribution"].sum(),
            "client_utility": frame["candidate_utility"].sum(),
            "drift_value": frame["drift_value"].sum(),
            "negative_drift_selections": int((frame["drift_value"] < 0).sum()),
        })
    return pd.DataFrame(rows)


def build_quality(runs):
    revisions = {run["config"]["git"]["revision"] for run in runs.values()}
    dirty_flags = {run["config"]["git"]["is_dirty"] for run in runs.values()}
    schemas = {run["manifest"]["schema_version"] for run in runs.values()}
    coverage = [
        {
            "method": method,
            "manifest_datasets": run["manifest"]["datasets"],
            "manifest_seeds": run["manifest"]["seeds"],
            "run_count": len(run["manifest"]["runs"]),
            "global_rows": len(run["global"]),
            "client_rows": len(run["client"]),
            "status": run["manifest"]["status"],
        }
        for method, run in runs.items()
    ]
    return {
        "same_git_revision": len(revisions) == 1,
        "git_revisions": sorted(revisions),
        "all_worktrees_clean": dirty_flags == {False},
        "schema_versions": sorted(schemas),
        "expected_design": {"datasets": ["emnist", "cifar10"], "seeds": 5, "runs_per_method": 10},
        "observed_coverage": coverage,
        "comparison_boundary": "Descriptive paired mechanism diagnosis for EMNIST seed 1234 only.",
    }


def source_object():
    return {
        "id": "s8_diagnostic_analysis",
        "path": "report_sources.sql",
        "query": {
            "engine": "python",
            "language": "python",
            "description": "Reconciles the three schema-2.3 result packages and computes paired round/client diagnostics.",
            "tables_used": [
                "global_rounds.csv",
                "client_rounds.csv",
                "summary.csv",
                "run_config.json",
                "manifest.json",
            ],
            "filters": {
                "dataset": "emnist",
                "seed": 1234,
                "rounds": "1-100",
                "methods": list(BATCHES),
            },
        },
    }


def build_artifact(summary, rounds, stable, quality, generated_at):
    component_rows = []
    for row in summary.to_dict("records"):
        component_rows.extend([
            {"method": row["method"], "component": "Model benefit", "value": row["total_model_benefit"]},
            {"method": row["method"], "component": "Carbon cost", "value": -row["total_carbon_cost"]},
            {"method": row["method"], "component": "Payment", "value": -row["total_payment"]},
            {"method": row["method"], "component": "Platform utility", "value": row["platform_utility"]},
        ])
    summary_rows = summary.replace({np.nan: None}).to_dict("records")
    round_rows = rounds.replace({np.nan: None}).to_dict("records")
    stable_rows = stable.replace({np.nan: None}).to_dict("records")
    source_id = "s8_diagnostic_analysis"
    title = "DICFL S8 机制诊断：稳定约束修复了空轮，但未修复效用目标"
    manifest = {
        "version": 1,
        "surface": "report",
        "title": title,
        "description": "EMNIST seed 1234 下 FPTAS-core、queue-only 与 Stable 的机制行为审计。",
        "generatedAt": generated_at,
        "cards": [],
        "charts": [
            {
                "id": "accuracy_curve",
                "title": "三种选择规则的测试精度",
                "subtitle": "EMNIST，seed 1234，100 轮；仅为描述性配对比较。",
                "type": "line",
                "dataset": "round_metrics",
                "sourceId": source_id,
                "valueFormat": "percent",
                "encodings": {
                    "x": {"field": "round", "type": "quantitative", "label": "通信轮次"},
                    "y": {"field": "accuracy", "type": "quantitative", "label": "测试精度"},
                    "color": {"field": "method", "type": "nominal", "label": "方法"},
                    "tooltip": [
                        {"field": "selected_clients", "type": "quantitative", "label": "入选客户端"},
                        {"field": "parameter_coverage", "type": "quantitative", "label": "参数覆盖", "format": "percent"},
                    ],
                },
            },
            {
                "id": "platform_utility",
                "title": "累计平台效用",
                "subtitle": "模型收益减去碳成本与支付；越高越好。",
                "type": "bar",
                "dataset": "summary_metrics",
                "sourceId": source_id,
                "encodings": {
                    "x": {"field": "method", "type": "nominal", "label": "方法"},
                    "y": {"field": "platform_utility", "type": "quantitative", "label": "累计平台效用"},
                    "tooltip": [
                        {"field": "total_model_benefit", "type": "quantitative", "label": "模型收益"},
                        {"field": "total_payment", "type": "quantitative", "label": "支付"},
                        {"field": "total_carbon_cost", "type": "quantitative", "label": "碳成本"},
                    ],
                },
            },
            {
                "id": "utility_components",
                "title": "平台效用分解",
                "subtitle": "正值为模型收益；负值为碳成本、支付与最终净效用。",
                "type": "bar",
                "dataset": "utility_components",
                "sourceId": source_id,
                "encodings": {
                    "x": {"field": "method", "type": "nominal", "label": "方法"},
                    "y": {"field": "value", "type": "quantitative", "label": "效用单位"},
                    "color": {"field": "component", "type": "nominal", "label": "组成"},
                },
            },
        ],
        "tables": [
            {
                "id": "summary_table",
                "title": "机制诊断汇总",
                "subtitle": "EMNIST seed 1234；精度差异未经多种子推断。",
                "dataset": "summary_metrics",
                "sourceId": source_id,
                "defaultSort": {"field": "platform_utility", "direction": "desc"},
                "columns": [
                    {"field": "method", "label": "方法", "type": "text"},
                    {"field": "final_accuracy", "label": "最终精度", "format": "percent"},
                    {"field": "platform_utility", "label": "平台效用", "format": "number"},
                    {"field": "total_payment", "label": "总支付", "format": "number"},
                    {"field": "total_carbon", "label": "总碳排", "format": "number"},
                    {"field": "mean_selected_clients", "label": "平均入选数", "format": "number"},
                    {"field": "participation_gini", "label": "参与 Gini", "format": "number"},
                ],
            },
            {
                "id": "stable_breakdown_table",
                "title": "Stable 的核心选择与稳定补齐",
                "subtitle": "补齐部分几乎全部具有负漂移价值。",
                "dataset": "stable_breakdown",
                "sourceId": source_id,
                "defaultSort": {"field": "selections", "direction": "desc"},
                "columns": [
                    {"field": "selection_component", "label": "组成", "type": "text"},
                    {"field": "selections", "label": "选择次数", "format": "number"},
                    {"field": "mean_p", "label": "平均 p", "format": "number"},
                    {"field": "payment", "label": "支付", "format": "number"},
                    {"field": "carbon", "label": "碳排", "format": "number"},
                    {"field": "contribution", "label": "贡献", "format": "number"},
                    {"field": "drift_value", "label": "漂移价值", "format": "number"},
                    {"field": "negative_drift_selections", "label": "负漂移次数", "format": "number"},
                ],
            },
        ],
        "sources": [{"id": source_id, "label": "S8 诊断派生数据", "path": "report_sources.sql"}],
        "blocks": [
            {"id": "title", "type": "markdown", "body": f"# {title}"},
            {
                "id": "technical_summary",
                "type": "markdown",
                "sourceId": source_id,
                "body": "## 技术结论\n\nStable 成功消除了空轮并满足覆盖约束，但它不是效用改进：最终精度为 **77.58%**，与 FPTAS-core 的 **77.60%** 几乎相同；累计平台效用却从 **-210.43** 降至 **-275.14**。Stable 的 261 次补齐中有 260 次为负漂移价值，说明当前稳定约束绕开了核心目标，而不是改进该目标。",
            },
            {
                "id": "scope",
                "type": "markdown",
                "sourceId": source_id,
                "body": "## 证据范围只有一个数据集和一个种子\n\n三个结果包均完整记录了 100 轮、每轮 100 个客户端状态，且来自同一干净提交 `cf9c59a...`。但每个包只有 **EMNIST × seed 1234** 一次运行，缺少计划中的 CIFAR-10 与其余四个种子，因此本报告只能诊断机制行为，不能给出显著性或泛化结论。",
            },
            {
                "id": "accuracy_text",
                "type": "markdown",
                "sourceId": source_id,
                "body": "## 更强覆盖主要改善早期训练，未改善最终精度\n\nQueue-only 和 Stable 在前 10 轮都达到约 64.4%，高于 FPTAS-core 的 58.6%；但第 100 轮三者都收敛到 77.1%–77.6%。Stable 的覆盖率与单轮精度增益秩相关仅为 -0.007，当前覆盖下限不能证明产生持续的学习收益。",
            },
            {"id": "accuracy_chart_block", "type": "chart", "chartId": "accuracy_curve"},
            {
                "id": "utility_text",
                "type": "markdown",
                "sourceId": source_id,
                "body": "## 平台效用下降由支付主导，而模型收益已经饱和\n\nStable 相比 FPTAS-core 只增加 1.89 的累计模型收益，却增加 45.28 的支付与 21.32 的碳成本，净平台效用因此下降 64.71。饱和收益函数在早期已释放大部分价值，后期继续补齐客户端主要增加成本。",
            },
            {"id": "utility_chart_block", "type": "chart", "chartId": "platform_utility"},
            {"id": "components_chart_block", "type": "chart", "chartId": "utility_components"},
            {
                "id": "objective_text",
                "type": "markdown",
                "sourceId": source_id,
                "body": "## 公平支付在当前目标中形成反向激励\n\n`γ=0.5` 会提高低参与客户端的支付，但支付同时以负号进入线性化平台价值。预算队列全程为零，无法改变这一结构；于是正目标候选比例从 Queue-only 的 22.73% 降至 FPTAS-core 的 9.71%，入选数从每轮 8.82 降至 4.73，并出现 7 个空轮。Stable 再以硬约束补入负目标候选，解决了训练稳定性，却进一步恶化平台目标。",
            },
            {"id": "stable_table_block", "type": "table", "tableId": "stable_breakdown_table"},
            {
                "id": "fairness_text",
                "type": "markdown",
                "sourceId": source_id,
                "body": "## Stable 也没有改善参与公平\n\n参与 Gini 从 Queue-only 的 0.221 上升到 Stable 的 0.314，最低可用条件参与率从 6.67% 降到 3.33%。确定性的漂移价值排序与覆盖锚点反复选择少数客户端，说明“至少 5 个客户端”并不等价于跨轮公平。",
            },
            {"id": "summary_table_block", "type": "table", "tableId": "summary_table"},
            {
                "id": "methods",
                "type": "markdown",
                "body": "## 口径与方法\n\n平台效用按每轮 `模型边际收益 - 碳成本 - 支付` 求和；FPTAS 优化的是带漂移项的线性化代理目标。比较保持相同 EMNIST、seed、可用客户端轨迹、学习率时钟和代码提交，仅改变 `γ`、选择规则及 Stable 约束。所有结论均为描述性诊断。",
            },
            {
                "id": "limitations",
                "type": "markdown",
                "body": "## 不确定性与限制\n\n单种子不能区分真实机制效应与训练噪声；CIFAR-10 未运行；当前报告没有精确求解器，因此尚未测量 FPTAS 相对离散最优解的 gap；准确率不是选择代理目标的直接组成部分，相关性不构成因果证据。",
            },
            {
                "id": "next_steps",
                "type": "markdown",
                "body": "## 下一步应先修目标，再扩大实验\n\n1. 将公平项从支付导致的负向选择效应中解耦，明确平台效用、社会福利与公平约束谁是主目标。\n2. 将 Stable 改为条件补齐：仅在空轮、低覆盖或预计训练失稳时触发，并限制允许的负目标损失。\n3. 把平均预算降到真实可活跃区间，否则预算队列永远为零，Lyapunov 预算控制无法被验证。\n4. 加入小规模精确 0-1 求解器，报告核心选择代理目标与精确最优值的 gap。\n5. 修正运行脚本后再完成 EMNIST/CIFAR-10 × 5 seeds，使用同种子配对比较和置信区间。",
            },
            {
                "id": "questions",
                "type": "markdown",
                "body": "## 仍需回答的问题\n\n论文声称最大化的是平台效用、社会福利，还是带长期约束的漂移加罚代理？公平奖励是否应计入客户端支付、平台选择奖励，还是作为显式约束？这两个定义必须先统一，否则“理论效用最大化”与实验指标会持续错位。",
            },
        ],
    }
    return {
        "surface": "report",
        "manifest": manifest,
        "snapshot": {
            "version": 1,
            "generatedAt": generated_at,
            "status": "partial",
            "datasets": {
                "summary_metrics": summary_rows,
                "round_metrics": round_rows,
                "utility_components": component_rows,
                "stable_breakdown": stable_rows,
            },
            "accessIssues": [{
                "id": "planned_replicates_missing",
                "dataset": "planned_experiment_grid",
                "message": "Only EMNIST seed 1234 is present; CIFAR-10 and four additional seeds per dataset are absent.",
            }],
        },
        "sources": [source_object()],
    }


def build_notebook(output_dir: Path):
    notebook = nbformat.v4.new_notebook()
    notebook["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    notebook["cells"] = [
        nbformat.v4.new_markdown_cell(
            "## tl;dr\n\nStable 消除了空轮，但 261 次补齐中有 260 次为负漂移价值；最终精度几乎不变，平台效用下降。"
        ),
        nbformat.v4.new_markdown_cell(
            "## Context & Methods\n\n读取派生 CSV，核对单种子配对结果。结论边界为 EMNIST、seed 1234、100 轮。"
        ),
        nbformat.v4.new_code_cell(
            "from pathlib import Path\nimport pandas as pd\noutput_dir = Path.cwd()\nsummary = pd.read_csv(output_dir / 'diagnostic_summary.csv')\npairwise = pd.read_csv(output_dir / 'pairwise_checks.csv')\nstable = pd.read_csv(output_dir / 'stable_selection_breakdown.csv')"
        ),
        nbformat.v4.new_markdown_cell("## Data"),
        nbformat.v4.new_code_cell("summary"),
        nbformat.v4.new_markdown_cell("## Results"),
        nbformat.v4.new_code_cell(
            "summary[['method','final_accuracy','platform_utility','total_payment','total_carbon','mean_selected_clients','participation_gini']]"
        ),
        nbformat.v4.new_code_cell("stable"),
        nbformat.v4.new_code_cell("pairwise"),
        nbformat.v4.new_markdown_cell(
            "## Takeaways\n\n1. Stable 是训练稳定性保障，不是效用改进。\n2. 公平支付在当前代理目标中降低候选漂移价值。\n3. 预算队列未激活，无法验证预算控制。\n4. 需要多种子、CIFAR-10 与精确求解器 gap。"
        ),
    ]
    notebook_path = output_dir / "s8_mechanism_diagnosis.ipynb"
    nbformat.write(notebook, notebook_path)
    return notebook_path


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    runs = load_runs(args.results_root.resolve())
    summary, rounds = build_metrics(runs)
    pairwise = build_pairwise(runs)
    stable = build_stable_breakdown(runs)
    quality = build_quality(runs)
    summary.to_csv(args.output_dir / "diagnostic_summary.csv", index=False)
    rounds.to_csv(args.output_dir / "round_metrics.csv", index=False)
    pairwise.to_csv(args.output_dir / "pairwise_checks.csv", index=False)
    stable.to_csv(args.output_dir / "stable_selection_breakdown.csv", index=False)
    with (args.output_dir / "data_quality.json").open("w", encoding="utf-8") as handle:
        json.dump(quality, handle, ensure_ascii=False, indent=2)
    generated_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    artifact = build_artifact(summary, rounds, stable, quality, generated_at)
    with (args.output_dir / "artifact.json").open("w", encoding="utf-8") as handle:
        json.dump(artifact, handle, ensure_ascii=False, indent=2)
    (args.output_dir / "report_sources.sql").write_text(
        "-- DuckDB queries for the reviewed datasets embedded in the S8 diagnostic report.\n"
        "SELECT * FROM read_csv_auto('diagnostic_summary.csv');\n"
        "SELECT * FROM read_csv_auto('round_metrics.csv');\n"
        "SELECT * FROM read_csv_auto('stable_selection_breakdown.csv');\n"
        "SELECT * FROM read_csv_auto('pairwise_checks.csv');\n",
        encoding="utf-8",
    )
    notebook_path = build_notebook(args.output_dir)
    print(f"Wrote diagnostic outputs to {args.output_dir.resolve()}")
    print(f"Notebook: {notebook_path.resolve()}")


if __name__ == "__main__":
    main()
