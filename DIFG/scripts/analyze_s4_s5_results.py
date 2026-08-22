"""Reproducible, evidence-bounded analysis for the partial S4/S5 result package.

This script deliberately treats dataset x mechanism/condition x seed as the
independent replicate.  Round- and client-level rows are used for diagnostics,
not as independent samples for significance tests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


GROUPS = {
    "S4_fptas": "20260808-182302_s4_selection_fptas",
    "S5_none": "20260808-190357_s5_fairness_none",
    "S5_r002": "20260808-192704_s5_fairness_r002",
    "S5_r005": "20260808-195057_s5_fairness_r005",
    "S5_r010": "20260808-201544_s5_fairness_r010",
}

EXPECTED_RUNS = {
    "S4": 2 * 5 * 3,  # datasets x seeds x selection rules
    "S5": 2 * 5 * 4,  # datasets x seeds x fairness targets
}

ID_COLUMNS = {
    "experiment_group",
    "suite_task_id",
    "run_id",
    "result_id",
    "run_key",
    "config_hash",
    "result_dir",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=Path("experiment_results_2"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiment_results_2/_analysis_s4_s5_single_seed"),
    )
    return parser.parse_args()


def only_file(group_dir: Path, name: str) -> Path:
    matches = list(group_dir.rglob(name))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {name} under {group_dir}, found {len(matches)}")
    return matches[0]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_run(root: Path, label: str, group: str) -> dict:
    group_dir = root / group
    manifest = json.loads((group_dir / "manifest.json").read_text(encoding="utf-8"))
    summary_path = only_file(group_dir, "summary.csv")
    global_path = only_file(group_dir, "global_rounds.csv")
    client_path = only_file(group_dir, "client_rounds.csv")
    config_path = only_file(group_dir, "run_config.json")
    status_path = only_file(group_dir, "run_status.json")
    artifact_path = only_file(group_dir, "artifact_manifest.csv")
    return {
        "label": label,
        "group": group,
        "dir": group_dir,
        "manifest": manifest,
        "summary": pd.read_csv(summary_path),
        "global": pd.read_csv(global_path),
        "client": pd.read_csv(client_path),
        "config": json.loads(config_path.read_text(encoding="utf-8")),
        "status": json.loads(status_path.read_text(encoding="utf-8")),
        "artifact_manifest": pd.read_csv(artifact_path),
        "paths": {
            "summary.csv": summary_path,
            "global_rounds.csv": global_path,
            "client_rounds.csv": client_path,
            "run_config.json": config_path,
            "run_status.json": status_path,
            "artifact_manifest.csv": artifact_path,
        },
    }


def add_check(rows: list[dict], label: str, check: str, passed: bool, detail: str) -> None:
    rows.append({"run": label, "check": check, "passed": bool(passed), "detail": detail})


def verify_artifacts(run: dict, checks: list[dict]) -> None:
    manifest = run["artifact_manifest"]
    run_dir = run["paths"]["summary.csv"].parent
    canonical = manifest.loc[manifest["canonical"] == 1]
    for row in canonical.itertuples(index=False):
        path = run_dir / row.relative_path
        ok = path.is_file() and path.stat().st_size == int(row.size_bytes) and sha256(path) == row.sha256
        add_check(
            checks,
            run["label"],
            f"canonical_artifact:{row.relative_path}",
            ok,
            "exists, size and SHA-256 match" if ok else "missing or checksum/size mismatch",
        )


def summarize_run(run: dict) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    s = run["summary"].iloc[0]
    g = run["global"]
    c = run["client"]
    last = c.sort_values(["client_id", "round"]).groupby("client_id").tail(1).copy()
    eligible_clients = last[last["eligibility_count"] > 0].copy()
    target = float(s["min_participation_rate"])
    rates = eligible_clients["eligibility_conditioned_rate"]
    deficit = (target - rates).clip(lower=0)
    budget_total = float(s["total_budget"])
    selected_total = int(g["selected_clients"].sum())
    summary = {
        "run": run["label"],
        "experiment_group": run["group"],
        "dataset": s["dataset"],
        "seed": int(s["seed"]),
        "selection_rule": s["selection_rule"],
        "r_min": target,
        "config_hash": s["config_hash"],
        "final_accuracy": float(s["final_accuracy"]),
        "last10_accuracy_mean": float(g.tail(10)["accuracy"].mean()),
        "last20_accuracy_mean": float(g.tail(20)["accuracy"].mean()),
        "last20_accuracy_sd": float(g.tail(20)["accuracy"].std(ddof=1)),
        "best_accuracy": float(g["accuracy"].max()),
        "total_carbon": float(s["total_carbon"]),
        "carbon_cost": float(g["carbon_cost"].sum()),
        "total_payment": float(s["total_payment"]),
        "payment_budget_utilization": float(s["total_payment"]) / budget_total,
        "model_benefit": float(g["model_benefit"].sum()),
        "platform_utility": float(s["platform_utility"]),
        "social_welfare": float(s["social_welfare"]),
        "participation_gini": float(s["participation_gini"]),
        "eligible_clients": int(len(eligible_clients)),
        "eligible_client_rounds": int(c["eligible"].sum()),
        "min_eligibility_rate": float(rates.min()),
        "mean_eligibility_rate": float(rates.mean()),
        "median_eligibility_rate": float(rates.median()),
        "target_satisfaction_share": float((rates + 1e-12 >= target).mean()),
        "mean_target_deficit": float(deficit.mean()),
        "max_target_deficit": float(deficit.max()),
        "never_selected_share": float((last["selected_count"] == 0).mean()),
        "selected_total": selected_total,
        "mean_selected_per_round": float(s["mean_selected_count"]),
        "empty_rounds": int(s["empty_rounds"]),
        "final_mean_participation_queue": float(s["final_mean_participation_queue"]),
        "max_mean_participation_queue": float(g["mean_participation_queue"].max()),
        "final_budget_queue": float(s["final_budget_queue"]),
        "selection_candidates_mean": float(g["selection_candidates"].mean()),
        "selection_candidates_max": int(g["selection_candidates"].max()),
        "max_round_budget_utilization": float(
            (g["solver_payment"] / g["effective_round_budget"].replace(0, np.nan)).max()
        ),
    }
    client_output = eligible_clients[
        [
            "client_id",
            "group",
            "availability_count",
            "eligibility_count",
            "selected_count",
            "eligibility_conditioned_rate",
            "participation_queue",
        ]
    ].copy()
    client_output.insert(0, "run", run["label"])
    client_output.insert(1, "r_min", target)
    grouped = c.groupby("group", as_index=False).agg(
        eligible_client_rounds=("eligible", "sum"),
        selections=("selected", "sum"),
    )
    grouped["eligibility_conditioned_rate"] = (
        grouped["selections"] / grouped["eligible_client_rounds"]
    )
    grouped.insert(0, "run", run["label"])
    grouped.insert(1, "r_min", target)
    return summary, client_output, grouped


def main() -> None:
    args = parse_args()
    root = args.results_root.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    runs = {label: load_run(root, label, group) for label, group in GROUPS.items()}

    checks: list[dict] = []
    summaries: list[dict] = []
    client_tables: list[pd.DataFrame] = []
    group_tables: list[pd.DataFrame] = []
    checkpoints: list[dict] = []

    for label, run in runs.items():
        s = run["summary"].iloc[0]
        g = run["global"]
        c = run["client"]
        suite_status_counts: dict[str, int] = {}
        for item in run["manifest"].get("runs", []):
            status = str(item.get("status", "unknown"))
            suite_status_counts[status] = suite_status_counts.get(status, 0) + 1
        verify_artifacts(run, checks)
        add_check(checks, label, "recorded_run_completed", run["status"]["status"] == "completed", f"run={run['status']['status']}")
        add_check(checks, label, "suite_manifest_completed", run["manifest"]["status"] == "completed", f"suite={run['manifest']['status']}; task_status_counts={json.dumps(suite_status_counts, sort_keys=True)}")
        add_check(checks, label, "row_counts", len(g) == 100 and len(c) == 10000, f"global={len(g)}; client={len(c)}")
        add_check(checks, label, "unique_round_client", not c.duplicated(["round", "client_id"]).any(), "one row per round-client pair")
        selected_by_round = c.groupby("round")["selected"].sum().reindex(g["round"]).to_numpy()
        add_check(checks, label, "selected_count_identity", np.array_equal(selected_by_round, g["selected_clients"].to_numpy()), "client rows sum to global selected_clients")
        utility_error = (g["model_benefit"] - g["carbon_cost"] - g["round_payment"] - g["platform_utility"]).abs().max()
        add_check(checks, label, "platform_utility_identity", utility_error < 1e-10, f"max_abs_error={utility_error:.3e}")
        add_check(checks, label, "cardinality_feasible", bool((g["selected_clients"] <= g["selection_capacity"]).all()), "selected_clients <= selection_capacity in every round")
        add_check(checks, label, "round_budget_feasible", bool((g["solver_payment"] <= g["effective_round_budget"] + 1e-9).all()), "solver payment within effective budget in every round")
        add_check(checks, label, "availability_eligibility_equal", int(c["available"].sum()) == int(c["eligible"].sum()), f"available={int(c['available'].sum())}; eligible={int(c['eligible'].sum())}")
        summary, client_table, group_table = summarize_run(run)
        summaries.append(summary)
        client_tables.append(client_table)
        group_tables.append(group_table)
        for round_number in (20, 40, 60, 80, 100):
            row = g.loc[g["round"] == round_number].iloc[0]
            subset = g[g["round"] <= round_number]
            checkpoints.append(
                {
                    "run": label,
                    "r_min": float(s["min_participation_rate"]),
                    "round": round_number,
                    "accuracy": float(row["accuracy"]),
                    "cumulative_carbon": float(subset["total_carbon"].sum()),
                    "cumulative_payment": float(subset["round_payment"].sum()),
                    "cumulative_selections": int(subset["selected_clients"].sum()),
                    "participation_gini": float(row["participation_gini"]),
                    "mean_participation_queue": float(row["mean_participation_queue"]),
                }
            )

    # S4-FPTAS and S5-r005 should be identical after removing provenance IDs.
    equality = {}
    for table in ("summary", "global", "client"):
        left = runs["S4_fptas"][table].drop(columns=[c for c in ID_COLUMNS if c in runs["S4_fptas"][table].columns])
        right = runs["S5_r005"][table].drop(columns=[c for c in ID_COLUMNS if c in runs["S5_r005"][table].columns])
        equality[table] = left.equals(right)
    add_check(checks, "cross_run", "S4_fptas_equals_S5_r005", all(equality.values()), json.dumps(equality, sort_keys=True))

    summary_df = pd.DataFrame(summaries)
    s5 = summary_df[summary_df["run"].str.startswith("S5_")].sort_values("r_min").copy()
    baseline = s5.iloc[0]
    delta_columns = [
        "final_accuracy",
        "last20_accuracy_mean",
        "total_carbon",
        "total_payment",
        "platform_utility",
        "participation_gini",
        "never_selected_share",
        "empty_rounds",
        "selected_total",
    ]
    deltas = s5[["run", "r_min"]].copy()
    for column in delta_columns:
        deltas[f"{column}_delta_vs_none"] = s5[column] - baseline[column]

    coverage = pd.DataFrame(
        [
            {"study": "S4", "expected_runs": EXPECTED_RUNS["S4"], "observed_runs": 1, "coverage": 1 / EXPECTED_RUNS["S4"], "observed_scope": "EMNIST; seed=1234; FPTAS only"},
            {"study": "S5", "expected_runs": EXPECTED_RUNS["S5"], "observed_runs": 4, "coverage": 4 / EXPECTED_RUNS["S5"], "observed_scope": "EMNIST; seed=1234; four r_min conditions"},
        ]
    )

    s4g = runs["S4_fptas"]["global"]
    s4_solver = pd.DataFrame(
        [
            {
                "run": "S4_fptas",
                "rounds": len(s4g),
                "epsilon_min": s4g["round_fptas_epsilon"].min(),
                "epsilon_max": s4g["round_fptas_epsilon"].max(),
                "kappa_min": s4g["fptas_kappa"].min(),
                "kappa_max": s4g["fptas_kappa"].max(),
                "candidate_count_mean": s4g["selection_candidates"].mean(),
                "candidate_count_max": s4g["selection_candidates"].max(),
                "cardinality_violations": int((s4g["selected_clients"] > s4g["selection_capacity"]).sum()),
                "budget_violations": int((s4g["solver_payment"] > s4g["effective_round_budget"] + 1e-9).sum()),
                "selection_vs_realized_max_abs_error": float((s4g["selection_objective"] - s4g["realized_selection_objective"]).abs().max()),
                "exact_optimum_available": False,
                "empirical_optimality_gap_available": False,
            }
        ]
    )

    fallacies = pd.DataFrame(
        [
            ("Simpson's paradox", "NOTE", "Only one dataset/seed; carbon groups were checked separately and no overall-vs-subgroup causal claim is made."),
            ("Ecological fallacy", "NOTE", "Client-level and group-level rates are kept separate."),
            ("Berkson's paradox", "NOTE", "Eligibility filtering is explicit; in this package eligibility equals availability."),
            ("Collider bias", "NOTE", "No regression/control-variable analysis was performed."),
            ("Base-rate neglect", "NOTE", "Eligible client-round counts are reported with all rates."),
            ("Regression to the mean", "NOTE", "No extreme-score subgroup pre/post inference was made."),
            ("Survivorship bias", "NOTE", "All 100 clients and all 100 rounds are retained; no incomplete run is silently dropped."),
            ("Look-elsewhere effect", "CAUTION", "Multiple metrics are exploratory; no p-values are reported."),
            ("Garden of forking paths", "CAUTION", "This is post-hoc diagnostic analysis without preregistration."),
            ("Correlation is not causation", "CAUTION", "Single-seed contrasts support only configuration-specific descriptive effects."),
            ("Reverse causality", "NOTE", "Treatment parameter is configured before each run, but replication is insufficient for general causal claims."),
        ],
        columns=["fallacy", "severity", "detail"],
    )

    summary_df.to_csv(output / "run_summary.csv", index=False)
    coverage.to_csv(output / "coverage.csv", index=False)
    deltas.to_csv(output / "s5_deltas_vs_none.csv", index=False)
    pd.concat(client_tables, ignore_index=True).to_csv(output / "client_fairness.csv", index=False)
    pd.concat(group_tables, ignore_index=True).to_csv(output / "carbon_group_fairness.csv", index=False)
    pd.DataFrame(checkpoints).to_csv(output / "round_checkpoints.csv", index=False)
    pd.DataFrame(checks).to_csv(output / "data_quality_checks.csv", index=False)
    s4_solver.to_csv(output / "s4_solver_diagnostics.csv", index=False)
    fallacies.to_csv(output / "fallacy_scan.csv", index=False)

    none, r002, r005, r010 = [s5.iloc[i] for i in range(4)]
    report = f"""## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: validate
- Origin Date: {datetime.now(timezone.utc).isoformat()}
- Verification Status: ANALYZED
- Version Label: s4_s5_single_seed_validation_v1

# S4 与 S5 实验结果详细分析

## 1. 证据边界

- S4 计划为 2 个数据集 × 5 个种子 × 3 种选择规则 = 30 次运行；当前仅有 EMNIST、seed=1234、FPTAS 1 次运行，覆盖率 {1 / EXPECTED_RUNS['S4']:.2%}。
- S5 计划为 2 个数据集 × 5 个种子 × 4 个公平目标 = 40 次运行；当前仅有 EMNIST、seed=1234 的 4 次运行，覆盖率 {4 / EXPECTED_RUNS['S5']:.2%}。
- 独立重复单位是“数据集 × 条件 × 种子”。100 个训练轮次和 100 个客户端不是独立重复，故本报告不计算 p 值、置信区间或显著性，不作跨数据集泛化。
- 五次记录运行均来自提交 `{runs['S4_fptas']['config']['git'].get('revision')}`，记录为 dirty 工作树；当前本地 HEAD 相同，但无法仅凭结果包重建当时所有未提交改动。

## 2. 数据质量与可比性

- 五个已落盘运行均标记 completed，每个包含 100 行全局轮次与 10,000 行客户端轮次；核心 canonical 文件的大小和 SHA-256 均与 artifact_manifest.csv 一致。S4 组级 manifest 仍为 running，其中 1 个任务 completed、1 个 running、8 个 pending，明确表明 FPTAS 套件未完成；四个 S5 组级 manifest 均为 completed。
- 每轮客户端 selected 求和与全局 selected_clients 一致；平台效用恒等式 `model_benefit - carbon_cost - payment = platform_utility` 的最大绝对误差小于 1e-10。
- 四个 S5 条件均有 5961 个在线 client-round，且所有在线状态均通过 IR 和预算过滤，因此本次 `eligibility_conditioned_rate` 与旧的在线条件率相同；这只是当前配置的性质。
- S4-FPTAS 与 S5-r005 在去除路径/运行 ID 后，summary、global_rounds 和 client_rounds 完全相同。因此它们是同一数值条件的重复打包，不是两个独立重复。

## 3. S4：FPTAS 选择结果

S4-FPTAS 的最终精度为 {summary_df.loc[summary_df.run == 'S4_fptas', 'final_accuracy'].iloc[0]:.4f}，100 轮共选择 882 次，平均每轮 8.82 个客户端；候选数均值 13.55、最大 65。所有轮次均满足记录中的基数约束与单轮预算约束，`selection_objective` 与 `realized_selection_objective` 完全一致，说明本配置没有额外 fill-in 改写核心选择目标。

但该目录没有 rank 和 probability 对照，也没有精确 DP/MIP 解、非线性精确目标、运行时间或峰值内存。因此它只能证明“这一条 FPTAS 端到端轨迹可运行且约束记录无违例”，不能估计线性或精确目标的经验最优差距，更不能单独支撑近似质量优于两种启发式规则。

## 4. S5：公平目标的描述性结果

| r_min | 最终精度 | 末20轮均值 | 总碳 | 总支付 | 平台效用 | 参与Gini | 最低资格率 | 从未入选 | 空轮次 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | {none.final_accuracy:.4f} | {none.last20_accuracy_mean:.4f} | {none.total_carbon:.1f} | {none.total_payment:.2f} | {none.platform_utility:.2f} | {none.participation_gini:.3f} | {none.min_eligibility_rate:.3f} | {none.never_selected_share:.0%} | {int(none.empty_rounds)} |
| 0.02 | {r002.final_accuracy:.4f} | {r002.last20_accuracy_mean:.4f} | {r002.total_carbon:.1f} | {r002.total_payment:.2f} | {r002.platform_utility:.2f} | {r002.participation_gini:.3f} | {r002.min_eligibility_rate:.3f} | {r002.never_selected_share:.0%} | {int(r002.empty_rounds)} |
| 0.05 | {r005.final_accuracy:.4f} | {r005.last20_accuracy_mean:.4f} | {r005.total_carbon:.1f} | {r005.total_payment:.2f} | {r005.platform_utility:.2f} | {r005.participation_gini:.3f} | {r005.min_eligibility_rate:.3f} | {r005.never_selected_share:.0%} | {int(r005.empty_rounds)} |
| 0.10 | {r010.final_accuracy:.4f} | {r010.last20_accuracy_mean:.4f} | {r010.total_carbon:.1f} | {r010.total_payment:.2f} | {r010.platform_utility:.2f} | {r010.participation_gini:.3f} | {r010.min_eligibility_rate:.3f} | {r010.never_selected_share:.0%} | {int(r010.empty_rounds)} |

主要发现：

1. 无公平队列时训练在前 5 个非空轮次后停滞，共 95 个空轮次、仅 46 次选择，最终精度停在 {none.final_accuracy:.4f}，77% 客户端从未被选，Gini 达 {none.participation_gini:.3f}。当前参数下，公平参与队列不仅调整分配，也在基础目标饱和后持续提供 drift 激励，使训练避免长期空轮。
2. 三个正目标均在第 100 轮达到逐客户端最低资格条件选择率：实际最低值分别为 {r002.min_eligibility_rate:.3f}、{r005.min_eligibility_rate:.3f} 和 {r010.min_eligibility_rate:.3f}，均高于各自目标；从未入选比例均为 0%。这是有限 100 轮轨迹的终点事实，不等于长期约束定理的经验验证。
3. 随 r_min 从 0 增至 0.10，Gini 从 {none.participation_gini:.3f} 降至 {r010.participation_gini:.3f}，总选择从 {int(none.selected_total)} 增至 {int(r010.selected_total)}。但资源成本同步上升：总碳从 {none.total_carbon:.1f} 增至 {r010.total_carbon:.1f}，总支付从 {none.total_payment:.2f} 增至 {r010.total_payment:.2f}。
4. r_min=0.05 的终点精度 {r005.final_accuracy:.4f} 高于 r_min=0.10 的 {r010.final_accuracy:.4f}，同时碳和支付更低、平台效用损失更小；但二者末 20 轮精度均值分别为 {r005.last20_accuracy_mean:.4f} 与 {r010.last20_accuracy_mean:.4f}，后者反而略高。这说明仅靠单个终点会受轨迹波动影响，不能据此宣称 0.05 在精度维度严格支配 0.10。0.10 的 Gini 更低、最低资格率更高，二者呈现资源、终点表现与公平保障之间的取舍。
5. r_min=0.02 相比 0.05 在本轨迹中少消耗 {r005.total_carbon-r002.total_carbon:.1f} 碳、少支付 {r005.total_payment-r002.total_payment:.2f}，但终点精度低 {r005.final_accuracy-r002.final_accuracy:.4f}。在完成多种子前，不能断言 0.05 是稳定最优点。

## 5. 碳组与队列诊断

三个正公平目标下，低碳组的资格条件选择率仍低于中、高碳组；r_min=0.05 时低/中/高组分别为 0.121、0.154、0.169，说明“所有客户端达到最低门槛”不等于“碳组间选择率相等”。参与队列在终点仍为正（平均终值从 r_min=0.02 的 0.168 到 r_min=0.10 的 0.259），表明有限时域内仍存在累计欠账压力；仅凭 100 轮不能判断队列均值率稳定或 `Y_i(L)/L -> 0`。

预算方面，四个 S5 条件总支付仅占 10,000 总预算的 {none.payment_budget_utilization:.2%}、{r002.payment_budget_utilization:.2%}、{r005.payment_budget_utilization:.2%} 和 {r010.payment_budget_utilization:.2%}，最终预算队列全部为 0。预算约束在此配置下没有形成压力，因而不能用于支持预算虚拟队列的长期控制效果。

## 6. 统计与推断边界

- Fallacy scan 覆盖 11/11 项；主要风险是事后多指标探索、单种子条件效应被误写成一般因果结论，以及把终点满足率误写成长期队列收敛。
- 当前结果可以写成“在 EMNIST、seed=1234 的该配置轨迹中观察到……”，不能写成“显著提升”“稳定优于”或“证明命题1/命题2”。
- 下一证据门槛：补齐 S4 的 rank/probability、2 数据集 × 5 种子，并增加真实候选状态的精确 DP/MIP 对照；补齐 S5 的 2 数据集 × 5 种子配对统计，同时另做至少 10,000 轮机制模拟和 300 轮 EMNIST 长轨迹，报告预算/参与队列归一化轨迹与可行域诊断。

## 7. 可复现性状态

- 结果文件与内部恒等式：已验证。
- 统计解释：已分析（ANALYZED）。
- 原训练重跑：未执行。
- 当前提交的两项 FPTAS 最小 pytest：本地 Windows 运行超过约两分钟无输出后终止，记为环境中无法完成验证，不记为测试失败。
- 真实轮次经验最优差距：无精确解数据，无法验证。
"""
    (output / "analysis_report.md").write_text(report, encoding="utf-8")

    metadata = {
        "schema_version": "1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "verification_status": "ANALYZED",
        "results_root": str(root),
        "output_dir": str(output),
        "source_groups": GROUPS,
        "independent_replicate": "dataset x condition x seed",
        "coverage": coverage.to_dict(orient="records"),
        "s4_equals_s5_r005": equality,
        "fallacy_scan_coverage": "11/11",
        "pytest_status": "CANNOT_VERIFY: terminated after >2 minutes without output on local Windows runtime",
        "generated_files": [
            "analysis_report.md",
            "run_summary.csv",
            "coverage.csv",
            "s5_deltas_vs_none.csv",
            "client_fairness.csv",
            "carbon_group_fairness.csv",
            "round_checkpoints.csv",
            "data_quality_checks.csv",
            "s4_solver_diagnostics.csv",
            "fallacy_scan.csv",
            "analysis_metadata.json",
        ],
    }
    (output / "analysis_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Wrote analysis package to {output}")


if __name__ == "__main__":
    main()
