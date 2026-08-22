"""Build the reader-facing notebook for the schema-2.4 S2 pilot audit."""

from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "experiment_results_2" / "_analysis_s2_theory_aligned_single_seed" / "s2_diagnostic_report"
NOTEBOOK = OUTPUT / "s2_single_seed_analysis.ipynb"


def main():
    notebook = nbf.v4.new_notebook()
    notebook["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    notebook["cells"] = [
        nbf.v4.new_markdown_cell(
            """# S2 模式2.4单种子诊断分析

## tl;dr

当前包只包含 EMNIST、seed 1234 和五种方法，共5次正式运行，而不是计划的50次运行。因此本分析仅为描述性试验读数。DICFL的总碳排放和参与Gini均为五方法最低，但最终精度排名第4，平台效用排名第2，社会福利排名第1。与FedGreen相比，DICFL最终精度高0.546个百分点、总碳低46.8%，但达到0.75精度时反而多消耗7.62%的碳，且平台效用低33.21。"""
        ),
        nbf.v4.new_markdown_cell(
            """## Context & Methods

独立重复单位定义为“数据集 × 方法 × 随机种子”。当前只有一个正式种子，因此不进行显著性检验、置信区间或多重比较校正。比较指标包括最终精度、最后10轮均值、总物理碳、达到0.75精度所需轮数及累计碳、平台效用、社会福利、参与Gini和机制约束。"""
        ),
        nbf.v4.new_code_cell(
            """from pathlib import Path
import subprocess, sys
import pandas as pd
from IPython.display import display, Image

ROOT = Path.cwd().parents[2]
PACKAGE = ROOT / 'experiment_results_2' / '20260808-155833_s2_main_core_theory_aligned_v3'
OUTPUT = ROOT / 'experiment_results_2' / '_analysis_s2_theory_aligned_single_seed' / 's2_diagnostic_report'
SCRIPT = ROOT / 'DIFG' / 'scripts' / 'analyze_s2_theory_aligned_single_seed.py'
subprocess.run([sys.executable, str(SCRIPT), '--package', str(PACKAGE), '--output_dir', str(OUTPUT)], check=True)
method_summary = pd.read_csv(OUTPUT / 'method_summary.csv')
pairwise = pd.read_csv(OUTPUT / 'dicfl_pairwise_descriptive.csv')
diagnostics = pd.read_csv(OUTPUT / 'dicfl_diagnostics.csv')
quality = pd.read_csv(OUTPUT / 'data_quality_report.csv')"""
        ),
        nbf.v4.new_markdown_cell("## Data quality and scope"),
        nbf.v4.new_code_cell("display(quality)"),
        nbf.v4.new_markdown_cell(
            "包内5个任务均完成、每个任务100轮、模式均为2.4，数据指纹、评估协议和Git revision一致。主要阻断项是正式设计覆盖率仅10%，且运行记录标记工作区为dirty；后者无法从结果包判断是否影响训练代码。"
        ),
        nbf.v4.new_markdown_cell("## Results"),
        nbf.v4.new_code_cell(
            "display(method_summary[['method','final_accuracy','last10_accuracy_mean','total_carbon','target_075_round','target_075_carbon','total_payment','platform_utility','social_welfare','participation_gini','mean_selected_count']])"
        ),
        nbf.v4.new_code_cell("display(Image(filename=str(OUTPUT / 'figures' / 'accuracy_curves.png')))"),
        nbf.v4.new_code_cell("display(Image(filename=str(OUTPUT / 'figures' / 'accuracy_carbon_comparison.png')))"),
        nbf.v4.new_code_cell("display(Image(filename=str(OUTPUT / 'figures' / 'pareto_accuracy_carbon.png')))"),
        nbf.v4.new_markdown_cell("### DICFL相对差异"),
        nbf.v4.new_code_cell("display(pairwise)"),
        nbf.v4.new_markdown_cell("### DICFL机制门禁与行为"),
        nbf.v4.new_code_cell("display(diagnostics)"),
        nbf.v4.new_markdown_cell(
            """## Takeaways

1. DICFL获得明显的总碳优势和当前样本中的最佳参与公平性，但精度收敛较慢。
2. 选择客户端平均训练强度仅0.287、中位数0.221，接近下界0.2；每轮平均选择8.82个客户端，平均参数覆盖率0.457。这是精度低于FedAvg、Oort和CAFE的直接机制解释。
3. 所有在线客户端都通过IR和支付可行性过滤，预算队列始终为零，累计支付只使用总预算的1.36%。因此本包不能证明IR筛选或Lyapunov预算控制在约束活跃时有效。
4. 最低资格条件选择率为0.0667，高于0.05目标；但只有100轮和一个种子，不能作长期公平保证。
5. 当前证据支持“碳—精度—公平权衡”，不支持“DICFL在平台效用上经验最优”或“五方法统计显著优越”。"""
        ),
    ]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, NOTEBOOK)
    print(NOTEBOOK)


if __name__ == "__main__":
    main()
