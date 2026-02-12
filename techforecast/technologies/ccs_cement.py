from __future__ import annotations

import math
from typing import Dict

from techforecast.core.finance import crf
from techforecast.technologies.spec_base import MetricModelSpec, TechConfig, TechSpec


def ccs_lcoc_per_t(metrics: Dict[str, float], exog: Dict[str, float], config: TechConfig, which: str) -> float:
    """Levelized cost of capture ($/tCO2 captured) for cement point-source capture."""
    capex = float(metrics["capex_per_tpy"])
    e_e = float(metrics["electricity_kWh_per_t"])
    h = float(metrics["heat_GJ_per_t"])

    r = float(exog.get("discount_rate", config.discount_rate))
    L = float(config.params.get("plant_life_years", 25.0))
    U = float(exog.get("uptime", config.params.get("uptime", 0.9)))
    p_e = float(exog.get("electricity_price_per_kWh", config.params.get("electricity_price_per_kWh", 0.07)))
    p_h = float(exog.get("heat_price_per_GJ", config.params.get("heat_price_per_GJ", 6.0)))

    FOM = float(config.params.get("fom_per_tpy_yr", 35.0))
    solv = float(config.params.get("solvent_cost_per_t", 6.0))
    ts = float(exog.get("transport_storage_per_t", config.params.get("transport_storage_per_t", 15.0)))

    if capex <= 0 or U <= 0:
        return float("inf")

    fixed = (crf(r, L) * capex + FOM) / U
    var = e_e * p_e + h * p_h + solv + ts
    return fixed + var


def ccs_penalty(metrics: Dict[str, float], exog: Dict[str, float], config: TechConfig, which: str) -> float:
    """Penalty ($/t) for MRV/permitting/liability uncertainty."""
    base = float(config.params.get("base_penalty_per_t", 0.0))
    if which == "newtech":
        base += float(config.params.get("newtech_extra_penalty_per_t", 0.0))
    return base


def ccs_maturity(metrics: Dict[str, float], config: TechConfig, which: str) -> bool:
    # Cement CCS is typically project-specific; treat maturity as meeting uptime target.
    U_req = float(config.params.get("uptime_req", 0.85))
    uptime = float(config.params.get("uptime", 0.9))
    return uptime >= U_req


def ccs_requirements(targets: Dict[str, float], exog: Dict[str, float], config: TechConfig) -> Dict[str, float]:
    """Inversion for max CAPEX per tpy given LCOC target and assumed energy intensities."""
    lcoc_target = float(targets["lcoc_target_per_t"])
    e_e = float(targets["electricity_kWh_per_t"])
    h = float(targets["heat_GJ_per_t"])

    r = float(exog.get("discount_rate", config.discount_rate))
    L = float(config.params.get("plant_life_years", 25.0))
    U = float(exog.get("uptime", config.params.get("uptime", 0.9)))
    p_e = float(exog.get("electricity_price_per_kWh", config.params.get("electricity_price_per_kWh", 0.07)))
    p_h = float(exog.get("heat_price_per_GJ", config.params.get("heat_price_per_GJ", 6.0)))

    FOM = float(config.params.get("fom_per_tpy_yr", 35.0))
    solv = float(config.params.get("solvent_cost_per_t", 6.0))
    ts = float(exog.get("transport_storage_per_t", config.params.get("transport_storage_per_t", 15.0)))

    var = e_e * p_e + h * p_h + solv + ts
    rhs = lcoc_target - var
    capex_max = (U * rhs - FOM) / crf(r, L) if rhs > 0 else float("nan")

    return {"capex_per_tpy_max": float(capex_max)}


def make_spec() -> TechSpec:
    metric_inc = {
        "capex_per_tpy": MetricModelSpec(
            metric="capex_per_tpy",
            model_type="auto",
            cum_col="cum_output",
            analogue_class="ccs_capture_capex",
            candidate_models=["two_factor_learning", "learning_curve", "log_linear", "linear"],
            description="CAPEX per tCO2/year capacity ($/tpy)",
        ),
        "electricity_kWh_per_t": MetricModelSpec(
            metric="electricity_kWh_per_t",
            model_type="auto",
            x_col="year",
            # Electricity intensity improves (declines) but cannot go below a practical floor.
            logistic_bounds=((30.0, 80.0, -1.0, 1990.0), (75.0, 250.0, -0.001, 2050.0)),
            logistic_p0=(60.0, 140.0, -0.06, 2020.0),
            candidate_models=["logistic", "log_linear", "linear", "constant"],
            value_min=30.0,
            value_max=300.0,
            description="Electricity intensity (kWh/tCO2)",
        ),
        "heat_GJ_per_t": MetricModelSpec(
            metric="heat_GJ_per_t",
            model_type="auto",
            x_col="year",
            # Heat intensity improves (declines) toward a floor.
            logistic_bounds=((0.5, 2.5, -1.0, 1990.0), (2.0, 6.0, -0.001, 2050.0)),
            logistic_p0=(1.5, 4.5, -0.05, 2020.0),
            candidate_models=["logistic", "log_linear", "linear", "constant"],
            value_min=0.5,
            value_max=10.0,
            description="Heat intensity (GJ/tCO2)",
        ),
    }

    metric_new = {
        "capex_per_tpy": MetricModelSpec(
            metric="capex_per_tpy",
            model_type="auto",
            cum_col="cum_output",
            analogue_class="ccs_capture_capex",
            candidate_models=["two_factor_learning", "learning_curve", "log_linear", "linear"],
            description="CAPEX per tCO2/year capacity ($/tpy)",
        ),
        "electricity_kWh_per_t": MetricModelSpec(
            metric="electricity_kWh_per_t",
            model_type="auto",
            x_col="year",
            logistic_bounds=((30.0, 80.0, -1.0, 1990.0), (75.0, 250.0, -0.001, 2050.0)),
            logistic_p0=(60.0, 150.0, -0.06, 2022.0),
            candidate_models=["logistic", "log_linear", "linear", "constant"],
            value_min=30.0,
            value_max=300.0,
            description="Electricity intensity (kWh/tCO2)",
        ),
        "heat_GJ_per_t": MetricModelSpec(
            metric="heat_GJ_per_t",
            model_type="auto",
            x_col="year",
            logistic_bounds=((0.5, 2.5, -1.0, 1990.0), (2.0, 6.0, -0.001, 2050.0)),
            logistic_p0=(1.5, 5.0, -0.05, 2022.0),
            candidate_models=["logistic", "log_linear", "linear", "constant"],
            value_min=0.5,
            value_max=10.0,
            description="Heat intensity (GJ/tCO2)",
        ),
    }

    default_config = TechConfig(
        beta=0.15,
        S_star=0.10,
        horizon_years=20,
        start_year=2026,
        inertia=0.7,
        pre_maturity_share_cap=0.01,
        discount_rate=0.09,
        params={
            "plant_life_years": 25.0,
            "uptime": 0.90,
            "uptime_req": 0.85,
            "electricity_price_per_kWh": 0.07,
            "heat_price_per_GJ": 6.0,
            "fom_per_tpy_yr": 35.0,
            "solvent_cost_per_t": 6.0,
            "transport_storage_per_t": 15.0,
            "base_penalty_per_t": 0.0,
            "newtech_extra_penalty_per_t": 0.0,
        },
    )

    return TechSpec(
        key="ccs_cement",
        name="Carbon Capture (Cement)",
        segment="Post-combustion capture at cement plants",
        metric_specs_incumbent=metric_inc,
        metric_specs_newtech=metric_new,
        default_config=default_config,
        tea_cost=ccs_lcoc_per_t,
        penalty=ccs_penalty,
        maturity=ccs_maturity,
        requirements=ccs_requirements,
        key_uncertainties=["capex_per_tpy", "electricity_kWh_per_t", "heat_GJ_per_t"],
    )
