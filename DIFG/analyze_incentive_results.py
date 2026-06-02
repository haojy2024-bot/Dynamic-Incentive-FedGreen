"""Analyze Dynamic Incentive-FedGreen experiment outputs.

Usage:
    python analyze_incentive_results.py --results_root experiment_results --output_dir experiment_analysis
"""
import argparse
import glob
import os

import pandas as pd
import matplotlib.pyplot as plt


def _load_csvs(results_root, filename):
    paths = glob.glob(os.path.join(results_root, "*", filename))
    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        frame["source_path"] = path
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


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


def analyze(results_root, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    client_df = _load_csvs(results_root, "client_rounds.csv")
    global_df = _load_csvs(results_root, "global_rounds.csv")

    if not client_df.empty:
        selected = client_df[client_df["selected"] == 1].copy()
        correlations = []
        for mechanism, group in selected.groupby("mechanism"):
            correlations.append({
                "mechanism": mechanism,
                "spearman_g_i_p_i": group["g_i"].corr(group["p_i"], method="spearman"),
                "spearman_d_i_p_i": group["d_i"].corr(group["p_i"], method="spearman"),
                "spearman_c_i_p_i": group["c_i"].corr(group["p_i"], method="spearman"),
            })
        pd.DataFrame(correlations).to_csv(os.path.join(output_dir, "property_correlations.csv"), index=False)

        _save_scatter(selected, "g_i", "p_i", os.path.join(output_dir, "property_1_carbon_vs_p.png"), color="group")
        _save_scatter(selected, "d_i", "p_i", os.path.join(output_dir, "property_2_data_value_vs_p.png"), color="group")
        _save_scatter(selected, "c_i", "p_i", os.path.join(output_dir, "property_cost_vs_p.png"), color="group")

        fairness = client_df.groupby(["mechanism", "dataset", "seed", "client_id", "group"])["selected"].sum().reset_index()
        fairness.to_csv(os.path.join(output_dir, "participation_counts.csv"), index=False)

    if not global_df.empty:
        _save_line(global_df, "round", "total_carbon", "mechanism", os.path.join(output_dir, "carbon_by_mechanism.png"))
        _save_line(global_df, "round", "accuracy", "mechanism", os.path.join(output_dir, "accuracy_by_mechanism.png"))
        if "participation_gini" in global_df:
            _save_line(global_df, "round", "participation_gini", "mechanism", os.path.join(output_dir, "fairness_gini_by_mechanism.png"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_root", default="experiment_results")
    parser.add_argument("--output_dir", default="experiment_analysis")
    args = parser.parse_args()
    analyze(args.results_root, args.output_dir)


if __name__ == "__main__":
    main()
