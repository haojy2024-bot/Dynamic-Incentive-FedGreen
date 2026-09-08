"""Auditable ex-post settlement under the fixed DICFL raw transfer rule.

Round reconstruction is exact only for the additive, unclipped transfer used
here. It is not evidence that a native baseline followed incentive constraints.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


def verify_run_artifacts(run_dir, *, include_clients=True):
    """Reject missing or modified canonical inputs before pandas can pad a tail."""
    run_dir = Path(run_dir)
    manifest = pd.read_csv(run_dir / "artifact_manifest.csv")
    names = ["run_config.json", "global_rounds.csv", "summary.csv"]
    if include_clients:
        names.append("client_rounds.csv")
    for name in names:
        rows = manifest[manifest["relative_path"] == name]
        if len(rows) != 1:
            raise ValueError(f"{run_dir}: expected one manifest record for {name}")
        record = rows.iloc[0]
        data = (run_dir / name).read_bytes()
        if len(data) != int(record["size_bytes"]) or hashlib.sha256(data).hexdigest() != record["sha256"]:
            raise ValueError(
                f"Artifact integrity failed: {run_dir / name}; "
                f"expected {int(record['size_bytes'])} bytes, found {len(data)}. "
                "Restore the complete original file. For utility-only reconstruction "
                "from verified round logs, explicitly use --payment_source round."
            )


def _numbers(frame, columns, label):
    absent = set(columns) - set(frame.columns)
    if absent:
        raise ValueError(f"{label}: missing columns {sorted(absent)}")
    values = frame[list(columns)].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError(f"{label}: missing/non-finite accounting inputs; no imputation is allowed")
    return values


def _parameters(config):
    args = config.get("arguments", {})
    cfg = config.get("incentive_config", {})
    def required(key, arg=None):
        value = cfg.get(key, args.get(arg or key))
        if value is None or not np.isfinite(float(value)):
            raise ValueError(f"Missing/non-finite settlement parameter: {key}")
        return float(value)
    ablation = cfg.get("ablation", args.get("ablation", "none"))
    alpha = required("alpha", "incentive_alpha")
    beta = required("beta", "incentive_beta")
    if ablation == "no_data_reward" or args.get("no_data_reward", False):
        alpha = 0.0
    if ablation == "no_carbon_penalty" or args.get("no_carbon_penalty", False):
        beta = 0.0
    return required("payment_base"), alpha, beta


def validate_round_history(global_df, config, summary):
    validate_paper_alignment(config)
    if len(summary) != 1:
        raise ValueError("Expected one summary row per run")
    n = int(config["arguments"]["n_rounds"])
    if global_df["round"].tolist() != list(range(1, n + 1)):
        raise ValueError("Round history must contain exactly the ordered configured horizon")
    cols = ["selected_clients", "round_contribution", "cumulative_contribution_before",
            "cumulative_contribution", "model_benefit", "carbon_cost", "total_carbon",
            "carbon_utility_scale", "round_payment", "platform_utility", "platform_carbon_weight"]
    _numbers(global_df, cols, "round history")
    cfg = config["incentive_config"]
    Q_FL_before = global_df["cumulative_contribution_before"].to_numpy()
    q = global_df["round_contribution"].to_numpy()
    vmax, xi = cfg["platform_value_max"], cfg["saturation_xi"]
    if vmax <= 0 or xi <= 0 or (q < 0).any():
        raise ValueError("Invalid saturating-benefit parameters or contribution")
    expected_benefit = vmax*(Q_FL_before+q)/(Q_FL_before+q+xi)-vmax*Q_FL_before/(Q_FL_before+xi)
    identities = [
        (global_df.carbon_utility_scale, cfg["carbon_utility_scale"], "configured carbon scale"),
        (global_df.platform_carbon_weight, cfg["platform_carbon_weight"], "configured carbon weight"),
        (Q_FL_before, np.r_[0.0, np.cumsum(q)[:-1]], "cumulative contribution before"),
        (global_df.cumulative_contribution, np.cumsum(q), "cumulative contribution"),
        (global_df.model_benefit, expected_benefit, "benefit increment"),
        (global_df.carbon_cost, global_df.total_carbon*global_df.carbon_utility_scale, "carbon scale"),
        (global_df.platform_utility, global_df.model_benefit-global_df.platform_carbon_weight*global_df.carbon_cost-global_df.round_payment, "logged utility"),
        ([global_df.round_payment.sum()], [summary.iloc[0]["total_payment"]], "summary payment"),
        ([global_df.platform_utility.sum()], [summary.iloc[0]["platform_utility"]], "summary utility"),
    ]
    for observed, expected, label in identities:
        if not np.allclose(observed, expected, rtol=1e-9, atol=1e-8):
            raise ValueError(f"Inconsistent {label}")


def validate_paper_alignment(config, clients=None):
    """Audit original Eq. (3), (6), (10), (13), (15) in physical-carbon units.

    Historical packages without the explicit mapping remain readable but do
    not obtain this additional symbol/response audit retroactively.
    """
    mapping = config.get("paper_alignment")
    if mapping is None:
        return False
    if (mapping.get("version") != "original_symbols_20260907"
            or mapping.get("carbon_basis") != "unscaled_C_i"
            or mapping.get("contribution_basis") != "Q_FL_cumulative"):
        raise ValueError("Unknown paper symbol mapping or quantity basis")
    cfg = config["incentive_config"]
    base, alpha, beta_code = _parameters(config)
    scale = cfg["carbon_utility_scale"]
    expected = {"alpha": alpha, "beta": beta_code*scale,
                "mu": cfg["platform_carbon_weight"]*scale, "phi": 0., "t_0": base,
                "V_max": cfg["platform_value_max"], "xi": cfg["saturation_xi"],
                "nu": cfg["lyapunov_nu"], "p_min": cfg["p_min"], "p_max": cfg["p_max"]}
    symbols = mapping.get("symbols", {})
    for symbol, value in expected.items():
        if symbol not in symbols or not np.isclose(symbols[symbol], value, rtol=1e-12, atol=0):
            raise ValueError(f"Inconsistent paper symbol {symbol}")
    if clients is None:
        return True
    _numbers(clients, ["available", "selected", "carbon"], "paper availability")
    if (not clients.available.isin([0, 1]).all()
            or not clients.selected.isin([0, 1]).all()
            or (clients.selected > clients.available).any()):
        raise ValueError("Paper x_i must satisfy binary x_i <= e_i")
    active = clients[clients.available.eq(1)]
    _numbers(active, ["theta_i", "g_i", "a_i", "F_i", "H_i", "c_i", "d_i", "p_i",
                      "candidate_carbon", "candidate_carbon_cost", "candidate_contribution"],
             "paper candidate quantities")
    # Eq. (3) includes x_i. Candidates are evaluated conditionally at x_i=1.
    C_i_if_selected = active.theta_i * active.a_i * active.p_i**2
    identities = [(active.theta_i, active.g_i, "theta_i legacy alias"),
                  (active.candidate_carbon, C_i_if_selected, "conditional C_i at x_i=1"),
                  (active.carbon, active.selected*C_i_if_selected, "C_i=x_i*theta_i*a_i*p_i^2"),
                  (clients.loc[clients.available.eq(0), "carbon"], 0., "offline C_i=0"),
                  (active.candidate_carbon_cost, scale*C_i_if_selected, "scaled conditional C_i"),
                  (active.candidate_contribution, active.d_i*active.p_i, "q_i=d_i*p_i")]
    incentive = cfg["mechanism"] in {"Incentive-FedGreen", "Fair-Incentive-FedGreen"}
    if incentive:
        _numbers(active, ["candidate_payment", "candidate_private_cost", "candidate_utility"], "paper response")
        T_i = base + alpha*active.d_i*active.p_i-symbols["beta"]*C_i_if_selected
        K_i = active.c_i*active.p_i**2 + active.F_i + active.H_i
        identities += [(active.candidate_payment, T_i, "T_i raw transfer"),
                       (active.candidate_private_cost, K_i, "K_i private cost"),
                       (active.candidate_utility, T_i-K_i, "U_i=T_i-K_i")]
        # Eq. (15) applies to the main response, not fixed-width/other ablations.
        if cfg.get("ablation", "none") == "none":
            denominator = 2*(symbols["beta"]*active.a_i*active.theta_i+active.c_i)
            if (denominator <= 0).any():
                raise ValueError("Main response lacks strict concavity")
            p_star = (alpha*active.d_i/denominator).clip(cfg["p_min"], cfg["p_max"])
            identities.append((active.p_i, p_star, "paper Eq. (15) response"))
    for observed, value, label in identities:
        if not np.allclose(observed, value, rtol=1e-9, atol=1e-8):
            raise ValueError(f"Inconsistent {label}")
    return True


def build_settled_rounds(global_df, configs_by_id, *, clients=None, source="client"):
    """Return audited payments, keeping native logged and ex-post metrics separate."""
    if source not in {"client", "round"}:
        raise ValueError("source must be client or round")
    keys = ["run_id", "round"]
    if global_df.duplicated(keys).any():
        raise ValueError("Duplicate run-round records")
    result = global_df.copy()
    _numbers(result, ["round", "selected_clients", "round_contribution", "carbon_cost",
                      "model_benefit", "platform_carbon_weight", "round_payment"], "global settlement")
    if not np.equal(result.selected_clients, np.floor(result.selected_clients)).all() or (result.selected_clients < 0).any():
        raise ValueError("Selected-client counts must be nonnegative integers")
    result["round_payment_aligned"] = np.nan
    result["paper_symbol_audit_performed"] = False
    for run_id, frame in result.groupby("run_id", sort=False):
        if str(run_id) not in configs_by_id:
            raise ValueError(f"Missing verified configuration for run {run_id}")
        base, alpha, beta = _parameters(configs_by_id[str(run_id)])
        result.loc[frame.index, "round_payment_aligned"] = (
            base*frame.selected_clients+alpha*frame.round_contribution-beta*frame.carbon_cost
        )
    incentive = result.method.isin(["Incentive-FedGreen", "Fair-Incentive-FedGreen"])
    if not np.allclose(result.loc[incentive, "round_payment_aligned"], result.loc[incentive, "round_payment"], rtol=1e-9, atol=1e-8):
        raise ValueError("DICFL raw transfer does not reconcile with round_payment")
    if source == "client":
        if clients is None or clients.empty:
            raise ValueError("Complete client-round records are required")
        if set(clients.run_id) != set(result.run_id):
            raise ValueError("Client and round run IDs must match")
        _numbers(clients, ["round", "client_id", "selected", "payment", "carbon_cost"], "client history")
        if not clients.selected.isin([0, 1]).all() or clients.duplicated(keys+["client_id"]).any():
            raise ValueError("Invalid selected flag or duplicate client-round records")
        for run_id, g in result.groupby("run_id"):
            c = clients[clients.run_id.eq(run_id)]
            audited = validate_paper_alignment(configs_by_id[str(run_id)], c)
            result.loc[g.index, "paper_symbol_audit_performed"] = audited
            grids = c.groupby("round").client_id.agg(frozenset)
            if set(grids.index) != set(g['round']) or len(set(grids)) != 1:
                raise ValueError(f"Incomplete client-round coverage for {run_id}")
        selected = clients[clients.selected.eq(1)].copy()
        _numbers(selected, ["d_i", "p_i", "candidate_carbon_cost", "candidate_contribution"], "selected clients")
        if not np.allclose(selected.candidate_contribution, selected.d_i*selected.p_i, rtol=1e-9, atol=1e-8):
            raise ValueError("Selected contribution does not match d_i * p_i")
        if not np.allclose(selected.carbon_cost, selected.candidate_carbon_cost, rtol=1e-9, atol=1e-8):
            raise ValueError("Selected candidate and realized carbon differ")
        unselected = clients[clients.selected.eq(0)]
        if not np.allclose(unselected[["payment", "carbon_cost"]], 0., atol=1e-8):
            raise ValueError("Unselected clients must have zero realized payment and carbon")
        selected["settled_payment"] = np.nan
        for run_id, frame in selected.groupby("run_id"):
            base, alpha, beta = _parameters(configs_by_id[str(run_id)])
            selected.loc[frame.index, "settled_payment"] = base+alpha*frame.d_i*frame.p_i-beta*frame.candidate_carbon_cost
        sums = selected.groupby(keys).agg(
            client_count=("selected", "sum"), client_payment=("settled_payment", "sum"),
            client_contribution=("candidate_contribution", "sum"), client_carbon=("candidate_carbon_cost", "sum"),
            native_payment=("payment", "sum"))
        checked = result.merge(sums, on=keys, how="left", validate="one_to_one")
        for name in sums.columns:
            checked[name] = checked[name].fillna(0.0)  # Empty selected sets only; coverage checked above.
        for left, right in [("selected_clients", "client_count"), ("round_payment_aligned", "client_payment"),
                            ("round_contribution", "client_contribution"), ("carbon_cost", "client_carbon"),
                            ("round_payment", "native_payment")]:
            if not np.allclose(checked[left], checked[right], rtol=1e-9, atol=1e-8):
                raise ValueError(f"Client/round mismatch: {left}; refuse partial settlement")
    result["platform_utility_aligned"] = result.model_benefit-result.platform_carbon_weight*result.carbon_cost-result.round_payment_aligned
    result["payment_source"] = source
    result["settlement_scope"] = "ex_post_raw_transfer_not_baseline_behavior"
    result["client_audit_performed"] = source == "client"
    return result
