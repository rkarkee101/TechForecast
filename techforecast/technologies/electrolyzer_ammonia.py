from __future__ import annotations

import math
from typing import Dict

from techforecast.core.finance import crf
from techforecast.technologies.spec_base import MetricModelSpec, TechConfig, TechSpec


def electrolyzer_lcoh_per_kg(metrics: Dict[str, float], exog: Dict[str, float], config: TechConfig, which: str) -> float:
    """Levelized cost of H2 ($/kg) for ammonia segment."""
    capex = float(metrics["capex_per_kW"])
    s_e = float(metrics["kWh_per_kg"])
    H_stack = float(metrics["stack_life_hours"])

    r = float(exog.get("discount_rate", config.discount_rate))
    L = float(config.params.get("plant_life_years", 20.0))
    U = float(exog.get("utilization", config.params.get("utilization", 0.5)))
    p_e = float(exog.get("electricity_price_per_kWh", config.params.get("electricity_price_per_kWh", 0.05)))

    FOM = float(config.params.get("fom_per_kW_yr", 25.0))
    rep_frac = float(config.params.get("stack_replacement_fraction", 0.35))
    c_var = float(config.params.get("var_cost_per_kg", 0.02))

    if capex <= 0 or s_e <= 0 or H_stack <= 0 or U <= 0:
        return float("inf")

    rep_cost = rep_frac * capex
    fixed_per_kW_yr = crf(r, L) * capex + FOM + rep_cost * (U * 8760.0) / H_stack

    fixed_per_kg = (s_e / (U * 8760.0)) * fixed_per_kW_yr
    elec_per_kg = p_e * s_e

    return elec_per_kg + fixed_per_kg + c_var


def electrolyzer_penalty(metrics: Dict[str, float], exog: Dict[str, float], config: TechConfig, which: str) -> float:
    H_stack = float(metrics["stack_life_hours"])
    H_req = float(config.params.get("qualified_stack_life_hours", 60000.0))
    w = float(config.params.get("penalty_per_missing_hour", 1e-7))
    pen = 0.0
    if H_stack < H_req:
        pen += w * (H_req - H_stack)
    if which == "newtech":
        pen += float(config.params.get("newtech_extra_penalty_per_kg", 0.0))
    return pen


def electrolyzer_maturity(metrics: Dict[str, float], config: TechConfig, which: str) -> bool:
    H_stack = float(metrics["stack_life_hours"])
    H_req = float(config.params.get("qualified_stack_life_hours", 60000.0))
    return H_stack >= H_req


def electrolyzer_requirements(targets: Dict[str, float], exog: Dict[str, float], config: TechConfig) -> Dict[str, float]:
    """Explicit inversions.

    Inputs (targets):
      lcoh_target_per_kg
      kWh_per_kg, stack_life_hours (assumed)

    Returns:
      capex_per_kW_max
      kWh_per_kg_max (approx)
    """
    lcoh_target = float(targets["lcoh_target_per_kg"])
    s_e = float(targets["kWh_per_kg"])
    H_stack = float(targets["stack_life_hours"])

    r = float(exog.get("discount_rate", config.discount_rate))
    L = float(config.params.get("plant_life_years", 20.0))
    U = float(exog.get("utilization", config.params.get("utilization", 0.5)))
    p_e = float(exog.get("electricity_price_per_kWh", config.params.get("electricity_price_per_kWh", 0.05)))

    FOM = float(config.params.get("fom_per_kW_yr", 25.0))
    rep_frac = float(config.params.get("stack_replacement_fraction", 0.35))
    c_var = float(config.params.get("var_cost_per_kg", 0.02))

    # capex threshold from inequality derived in the earlier framework
    # lcoh = p_e*s_e + (s_e/(U*8760))*(CRF*capex + FOM + rep_frac*capex*(U*8760)/H_stack) + c_var
    # Rearrange for capex:
    # (s_e/(U*8760))*(CRF + rep_frac*(U*8760)/H_stack)*capex <= lcoh_target - p_e*s_e - c_var - (s_e/(U*8760))*FOM

    rhs = lcoh_target - p_e * s_e - c_var - (s_e / (U * 8760.0)) * FOM
    denom = (s_e / (U * 8760.0)) * (crf(r, L) + rep_frac * (U * 8760.0) / H_stack)
    if denom <= 0:
        capex_max = float("nan")
    else:
        capex_max = rhs / denom

    # Approx efficiency threshold if capex held fixed at some nominal capex
    capex_nom = float(targets.get("capex_nominal_per_kW", capex_max if math.isfinite(capex_max) else 800.0))
    rep_cost = rep_frac * capex_nom
    fixed_per_kW_yr = crf(r, L) * capex_nom + FOM + rep_cost * (U * 8760.0) / H_stack
    denom2 = p_e + fixed_per_kW_yr / (U * 8760.0)
    if denom2 <= 0:
        s_e_max = float("nan")
    else:
        s_e_max = (lcoh_target - c_var) / denom2

    return {
        "capex_per_kW_max": float(capex_max),
        "kWh_per_kg_max": float(s_e_max),
    }


def make_spec() -> TechSpec:
    metric_inc = {
        "capex_per_kW": MetricModelSpec(
            metric="capex_per_kW",
            model_type="auto",
            cum_col="cum_output",
            analogue_class="electrolyzer_capex",
            candidate_models=["two_factor_learning", "learning_curve", "log_linear", "linear"],
            description="Installed CAPEX ($/kW)",
        ),
        "kWh_per_kg": MetricModelSpec(
            metric="kWh_per_kg",
            model_type="auto",
            x_col="year",
            # Electricity intensity improves (declines) toward a thermodynamic/practical floor.
            # Use a decreasing logistic (k<0) to avoid unrealistic extrapolation.
            logistic_bounds=((33.0, 45.0, -1.0, 1990.0), (42.0, 80.0, -0.001, 2050.0)),
            logistic_p0=(38.0, 60.0, -0.06, 2022.0),
            candidate_models=["logistic", "log_linear", "linear", "constant"],
            value_min=33.0,
            value_max=90.0,
            description="Electricity intensity (kWh/kg H2)",
        ),
        "stack_life_hours": MetricModelSpec(
            metric="stack_life_hours",
            model_type="auto",
            x_col="year",
            logistic_bounds=((5000.0, 60000.0, 0.0, 2000.0), (50000.0, 250000.0, 0.60, 2050.0)),
            logistic_p0=(15000.0, 120000.0, 0.10, 2030.0),
            candidate_models=["logistic", "log_linear", "linear", "constant"],
            value_min=1000.0,
            value_max=400000.0,
            description="Stack life (hours)",
        ),
    }

    metric_new = {
        "capex_per_kW": MetricModelSpec(
            metric="capex_per_kW",
            model_type="auto",
            cum_col="cum_output",
            analogue_class="electrolyzer_capex",
            candidate_models=["two_factor_learning", "learning_curve", "log_linear", "linear"],
            description="Installed CAPEX ($/kW)",
        ),
        "kWh_per_kg": MetricModelSpec(
            metric="kWh_per_kg",
            model_type="auto",
            x_col="year",
            logistic_bounds=((33.0, 45.0, -1.0, 1990.0), (42.0, 80.0, -0.001, 2050.0)),
            logistic_p0=(38.0, 60.0, -0.06, 2022.0),
            candidate_models=["logistic", "log_linear", "linear", "constant"],
            value_min=33.0,
            value_max=90.0,
            description="Electricity intensity (kWh/kg H2)",
        ),
        "stack_life_hours": MetricModelSpec(
            metric="stack_life_hours",
            model_type="auto",
            x_col="year",
            logistic_bounds=((2000.0, 60000.0, 0.0, 2000.0), (50000.0, 250000.0, 0.80, 2050.0)),
            logistic_p0=(8000.0, 120000.0, 0.12, 2032.0),
            candidate_models=["logistic", "log_linear", "linear", "constant"],
            value_min=1000.0,
            value_max=400000.0,
            description="Stack life (hours)",
        ),
    }

    default_config = TechConfig(
        beta=1.5,
        S_star=0.10,
        horizon_years=20,
        start_year=2026,
        inertia=0.6,
        pre_maturity_share_cap=0.01,
        discount_rate=0.08,
        params={
            "plant_life_years": 20.0,
            "utilization": 0.55,
            "electricity_price_per_kWh": 0.05,
            "fom_per_kW_yr": 25.0,
            "stack_replacement_fraction": 0.35,
            "var_cost_per_kg": 0.02,
            "qualified_stack_life_hours": 60000.0,
            "penalty_per_missing_hour": 2e-7,
            "newtech_extra_penalty_per_kg": 0.0,
        },
    )

    return TechSpec(
        key="electrolyzer_ammonia",
        name="Electrolyzers (Green H2)",
        segment="Green H2 for ammonia",
        metric_specs_incumbent=metric_inc,
        metric_specs_newtech=metric_new,
        default_config=default_config,
        tea_cost=electrolyzer_lcoh_per_kg,
        penalty=electrolyzer_penalty,
        maturity=electrolyzer_maturity,
        requirements=electrolyzer_requirements,
        key_uncertainties=["capex_per_kW", "kWh_per_kg", "stack_life_hours"],
    )
