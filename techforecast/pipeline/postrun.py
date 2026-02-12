from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from techforecast.core.adoption import share_delta_for_target
from techforecast.pipeline.io import ensure_dir, json_load, json_dump, read_csv_required
from techforecast.reporting.analysis import compute_sensitivity, parity_stats, success_stats
from techforecast.reporting.plots import (
    plot_cost_trajectory,
    plot_share_trajectory,
    plot_probability_curve,
    plot_histogram,
    plot_sensitivity_bar,
)
from techforecast.reporting.report_pdf import build_report
from techforecast.technologies.registry import get_tech_spec


def _value_at_year(df: pd.DataFrame, year: int, col: str, default: float) -> float:
    if col not in df.columns:
        return float(default)
    sub = df[df["year"] == year]
    if not sub.empty:
        v = sub[col].iloc[0]
        return float(default) if pd.isna(v) else float(v)
    sub2 = df[df["year"] <= year].sort_values("year")
    if not sub2.empty:
        v = sub2[col].iloc[-1]
        return float(default) if pd.isna(v) else float(v)
    sub3 = df.sort_values("year")
    if not sub3.empty:
        v = sub3[col].iloc[0]
        return float(default) if pd.isna(v) else float(v)
    return float(default)


def postrun_main(*, tech: str, results_dir: Path, out_dir: Path) -> None:
    spec = get_tech_spec(tech)
    ensure_dir(out_dir)

    meta = json_load(results_dir / "run_metadata.json")
    cfg = meta.get("config", {})

    df_yearly = read_csv_required(results_dir / "yearly_summary.csv")
    df_samples = read_csv_required(results_dir / "sample_outputs.csv")

    # Optional: exact exogenous table used in run
    df_exog = None
    exog_path = results_dir / "exogenous.csv"
    if exog_path.exists():
        df_exog = read_csv_required(exog_path)

    draws = np.load(results_dir / "draws.npz", allow_pickle=True)
    years = draws["years"].astype(int)
    share = draws["share"]
    G_inc = draws["G_inc"]
    G_new = draws["G_new"]
    parity_year = draws["parity_year"]
    success_year = draws["success_year"]

    start_year = int(years[0])
    end_year = int(years[-1])

    # Headline stats
    pstat = parity_stats(parity_year, end_year)
    sstat = success_stats(success_year)

    # Identify a "target year" for threshold reporting
    if math.isfinite(pstat.get("parity_year_p50", float("nan"))):
        target_year = int(round(pstat["parity_year_p50"]))
    else:
        target_year = end_year

    # Median metrics at target year (from stored draws)
    yi = int(np.where(years == target_year)[0][0]) if target_year in years else -1
    med_metrics_new: Dict[str, float] = {}
    med_metrics_inc: Dict[str, float] = {}
    for m in spec.key_uncertainties:
        k_new = f"new_{m}"
        k_inc = f"inc_{m}"
        if k_new in draws:
            med_metrics_new[m] = float(np.nanquantile(draws[k_new][:, yi], 0.50))
        if k_inc in draws:
            med_metrics_inc[m] = float(np.nanquantile(draws[k_inc][:, yi], 0.50))

    # Compute cost threshold for reaching share S* (inversion of logit)
    beta = float(cfg.get("beta", 1.0))
    S_star = float(cfg.get("S_star", 0.2))
    delta = share_delta_for_target(S_star, beta) if beta > 0 else 0.0

    G_inc_med_target = float(np.nanquantile(G_inc[:, yi], 0.50))
    cost_threshold = G_inc_med_target + delta

    # Build requirement inversion using technology-specific formula
    req: Dict[str, float] = {}

    # Map generic target key names used by each technology module
    targets: Dict[str, float] = {}
    if tech == "pv_utility":
        targets = {
            "lcoe_target_mwh": cost_threshold,
            "eta": med_metrics_new.get("eta", float("nan")),
            "degradation": med_metrics_new.get("degradation", float("nan")),
            "life": med_metrics_new.get("life", float("nan")),
        }
    elif tech == "battery_ev":
        targets = {
            "lcod_target_per_km": cost_threshold,
            "cycle_life": med_metrics_new.get("cycle_life", float("nan")),
        }
    elif tech == "electrolyzer_ammonia":
        targets = {
            "lcoh_target_per_kg": cost_threshold,
            "kWh_per_kg": med_metrics_new.get("kWh_per_kg", float("nan")),
            "stack_life_hours": med_metrics_new.get("stack_life_hours", float("nan")),
        }
    elif tech == "ccs_cement":
        targets = {
            "lcoc_target_per_t": cost_threshold,
            "electricity_kWh_per_t": med_metrics_new.get("electricity_kWh_per_t", float("nan")),
            "heat_GJ_per_t": med_metrics_new.get("heat_GJ_per_t", float("nan")),
        }
    elif tech == "ai_inference":
        targets = {
            "cost_target_per_million_tokens": cost_threshold,
            "hw_cost_per_device": med_metrics_new.get("hw_cost_per_device", float("nan")),
            "power_kW": med_metrics_new.get("power_kW", float("nan")),
            "throughput_tokens_per_s": med_metrics_new.get("throughput_tokens_per_s", float("nan")),
        }
    elif tech == "quantum_ft":
        targets = {
            "cost_target_per_instance": cost_threshold,
            "tau_phys_s": med_metrics_new.get("tau_phys_s", float("nan")),
            "annual_cost_usd": med_metrics_new.get("annual_cost_usd", float("nan")),
        }
    elif tech == "hts_magnet":
        targets = {
            "cost_target_per_Tm": cost_threshold,
            "J_e_A_per_mm2": med_metrics_new.get("J_e_A_per_mm2", float("nan")),
        }

    # Exogenous values at the target year (fallbacks come from config)
    if df_exog is not None:
        exog = {
            "discount_rate": _value_at_year(df_exog, target_year, "discount_rate", float(cfg.get("discount_rate", 0.08))),
            "electricity_price_per_kWh": _value_at_year(df_exog, target_year, "electricity_price_per_kWh", float(cfg.get("params", {}).get("electricity_price_per_kWh", 0.10)) if isinstance(cfg.get("params", {}), dict) else 0.10),
            "heat_price_per_GJ": _value_at_year(df_exog, target_year, "heat_price_per_GJ", float(cfg.get("params", {}).get("heat_price_per_GJ", 6.0)) if isinstance(cfg.get("params", {}), dict) else 6.0),
            "utilization": _value_at_year(df_exog, target_year, "utilization", float(cfg.get("params", {}).get("utilization", 0.5)) if isinstance(cfg.get("params", {}), dict) else 0.5),
            "uptime": _value_at_year(df_exog, target_year, "uptime", float(cfg.get("params", {}).get("uptime", 0.9)) if isinstance(cfg.get("params", {}), dict) else 0.9),
            "transport_storage_per_t": _value_at_year(df_exog, target_year, "transport_storage_per_t", float(cfg.get("params", {}).get("transport_storage_per_t", 15.0)) if isinstance(cfg.get("params", {}), dict) else 15.0),
        }
    else:
        exog = {"discount_rate": float(cfg.get("discount_rate", 0.08))}

    if targets:
        try:
            from techforecast.technologies.spec_base import TechConfig

            cfg_obj = TechConfig(
                beta=float(cfg.get("beta", 1.0)),
                S_star=float(cfg.get("S_star", 0.2)),
                horizon_years=int(cfg.get("horizon_years", 20)),
                start_year=int(cfg.get("start_year", start_year)),
                inertia=float(cfg.get("inertia", 1.0)),
                pre_maturity_share_cap=float(cfg.get("pre_maturity_share_cap", 0.0)),
                discount_rate=float(cfg.get("discount_rate", 0.08)),
                params=dict(cfg.get("params", {})) if isinstance(cfg.get("params", {}), dict) else {},
            )
            req = spec.requirements(targets, exog, cfg_obj)
        except Exception as e:
            req = {"requirements_error": str(e)}

    # Sensitivity: parity_year and success_year vs baseline predictors
    predictor_cols = [c for c in df_samples.columns if c.startswith("new_")]
    sens_parity = compute_sensitivity(df_samples, target_col="parity_year", predictor_cols=predictor_cols)
    sens_success = compute_sensitivity(df_samples, target_col="success_year", predictor_cols=predictor_cols)

    # Generate plots
    plots: List[Path] = []
    cost_plot = out_dir / "cost_trajectory.png"
    plot_cost_trajectory(years, G_inc, G_new, ylabel="Generalized cost (segment units)", outpath=cost_plot)
    plots.append(cost_plot)

    share_plot = out_dir / "share_trajectory.png"
    plot_share_trajectory(years, share, S_star=S_star, outpath=share_plot)
    plots.append(share_plot)

    pparity = df_yearly["p_parity"].astype(float).values
    psuccess = df_yearly["p_success"].astype(float).values

    ppar_plot = out_dir / "p_parity.png"
    plot_probability_curve(years, pparity, ylabel="P(parity)", outpath=ppar_plot)
    plots.append(ppar_plot)

    psuc_plot = out_dir / "p_success.png"
    plot_probability_curve(years, psuccess, ylabel="P(share ≥ S*)", outpath=psuc_plot)
    plots.append(psuc_plot)

    hist_plot = out_dir / "parity_year_hist.png"
    plot_histogram(parity_year, xlabel="Parity year", outpath=hist_plot)
    plots.append(hist_plot)

    sens_plot = out_dir / "sensitivity_parity.png"
    plot_sensitivity_bar(sens_parity, outpath=sens_plot, top_n=10)
    if sens_plot.exists():
        plots.append(sens_plot)

    # Build report text blocks
    headline = {
        "P(parity by end)": f"{pstat['p_parity_by_end']:.2f}",
        "Parity year (median [p05, p95])": f"{pstat.get('parity_year_p50', float('nan')):.0f} [{pstat.get('parity_year_p05', float('nan')):.0f}, {pstat.get('parity_year_p95', float('nan')):.0f}]",
        "P(reach S* by end)": f"{sstat['p_success_by_end']:.2f}",
        "Success year (median [p05, p95])": f"{sstat.get('success_year_p50', float('nan')):.0f} [{sstat.get('success_year_p05', float('nan')):.0f}, {sstat.get('success_year_p95', float('nan')):.0f}]",
        "Target year for thresholds": str(target_year),
    }

    requirement_lines: List[str] = []
    if req and "requirements_error" not in req:
        # Create technology-aware lines when possible
        def fmt(x: float) -> str:
            if x is None or not math.isfinite(float(x)):
                return "N/A"
            # compact formatting
            ax = abs(float(x))
            if ax >= 1000:
                return f"{float(x):.3g}"
            if ax >= 1:
                return f"{float(x):.3f}"
            return f"{float(x):.3g}"

        if tech == "pv_utility" and "module_price_per_W_max" in req:
            thr = float(req["module_price_per_W_max"])
            cur = med_metrics_new.get("module_price_per_W", float("nan"))
            requirement_lines.append(f"Module price must be ≤ {fmt(thr)} $/Wdc (median forecast {fmt(cur)} $/Wdc).")
        elif tech == "battery_ev" and "pack_cost_per_kWh_max" in req:
            thr = float(req["pack_cost_per_kWh_max"])
            cur = med_metrics_new.get("pack_cost_per_kWh", float("nan"))
            requirement_lines.append(f"Pack cost must be ≤ {fmt(thr)} $/kWh (median forecast {fmt(cur)} $/kWh).")
            if "cycle_life_min_no_replacement" in req:
                requirement_lines.append(f"To avoid pack replacement: cycle life ≥ {fmt(req['cycle_life_min_no_replacement'])} cycles.")
        elif tech == "electrolyzer_ammonia":
            if "capex_per_kW_max" in req:
                thr = float(req["capex_per_kW_max"])
                cur = med_metrics_new.get("capex_per_kW", float("nan"))
                requirement_lines.append(f"CAPEX must be ≤ {fmt(thr)} $/kW (median forecast {fmt(cur)} $/kW).")
            if "kWh_per_kg_max" in req:
                thr = float(req["kWh_per_kg_max"])
                cur = med_metrics_new.get("kWh_per_kg", float("nan"))
                requirement_lines.append(f"Electricity intensity must be ≤ {fmt(thr)} kWh/kg (median forecast {fmt(cur)} kWh/kg).")
        elif tech == "ccs_cement" and "capex_per_tpy_max" in req:
            thr = float(req["capex_per_tpy_max"])
            cur = med_metrics_new.get("capex_per_tpy", float("nan"))
            requirement_lines.append(f"CAPEX must be ≤ {fmt(thr)} $/(tCO2/yr) (median forecast {fmt(cur)} $/(tCO2/yr)).")
        elif tech == "ai_inference":
            if "throughput_tokens_per_s_min" in req:
                thr = float(req["throughput_tokens_per_s_min"])
                cur = med_metrics_new.get("throughput_tokens_per_s", float("nan"))
                requirement_lines.append(f"Throughput must be ≥ {fmt(thr)} tokens/s (median forecast {fmt(cur)} tokens/s).")
            if "hw_cost_per_device_max" in req:
                thr = float(req["hw_cost_per_device_max"])
                cur = med_metrics_new.get("hw_cost_per_device", float("nan"))
                requirement_lines.append(f"Hardware cost must be ≤ {fmt(thr)} $/device (median forecast {fmt(cur)} $/device).")
        elif tech == "quantum_ft":
            if "p_phys_max" in req:
                thr = float(req["p_phys_max"])
                cur = med_metrics_new.get("p_phys", float("nan"))
                requirement_lines.append(f"Physical error rate must be ≤ {fmt(thr)} (median forecast {fmt(cur)}).")
            if "N_phys_min" in req:
                requirement_lines.append(f"Minimum physical qubits (for cost target): {fmt(req['N_phys_min'])}.")
        elif tech == "hts_magnet" and "conductor_cost_per_kAm_max" in req:
            thr = float(req["conductor_cost_per_kAm_max"])
            cur = med_metrics_new.get("conductor_cost_per_kAm", float("nan"))
            requirement_lines.append(f"Conductor cost must be ≤ {fmt(thr)} $/kA·m (median forecast {fmt(cur)} $/kA·m).")
        else:
            # fallback: dump key-values
            for k, v in req.items():
                requirement_lines.append(f"{k} = {v}")

        requirement_lines.append(
            f"Interpreted at year {target_year}. Cost threshold comes from share inversion: G_new ≤ G_inc + Δ, where Δ={delta:.3g} for S*={S_star:.3g} and β={beta:.3g}."
        )
    elif req and "requirements_error" in req:
        requirement_lines.append(f"Requirement inversion failed: {req['requirements_error']}")
    else:
        requirement_lines.append("No requirement inversion computed.")

    uncertainty_lines: List[str] = []
    if sens_parity is not None and len(sens_parity) > 0:
        top = sens_parity.head(5)
        for _, r in top.iterrows():
            uncertainty_lines.append(f"Parity sensitivity: {r['predictor']} (|ρ|={r['abs_r']:.2f})")
        uncertainty_lines.append("Collect tighter distributions on the top-ranked predictors to reduce parity-year uncertainty.")
    else:
        uncertainty_lines.append("Sensitivity could not be computed (insufficient finite parity years).")

    # Write report PDF
    pdf_path = out_dir / f"{tech}_forecast_report.pdf"
    build_report(
        outpath=pdf_path,
        title=f"{spec.name} — Technology Forecast",
        segment=spec.segment,
        config=cfg,
        headline=headline,
        requirement_lines=requirement_lines,
        uncertainty_lines=uncertainty_lines,
        plots=plots,
    )

    # Write machine-readable summary
    json_dump(
        {
            "tech": tech,
            "headline": headline,
            "requirements": req,
            "parity_stats": pstat,
            "success_stats": sstat,
        },
        out_dir / "postrun_summary.json",
    )

    # Save sensitivity tables
    if sens_parity is not None and len(sens_parity) > 0:
        sens_parity.to_csv(out_dir / "sensitivity_parity.csv", index=False)
    if sens_success is not None and len(sens_success) > 0:
        sens_success.to_csv(out_dir / "sensitivity_success.csv", index=False)

    print(f"[postrun] Wrote report for {tech} to {out_dir}")
