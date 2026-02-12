from __future__ import annotations

from typing import Dict
from techforecast.core.finance import pv_sum_degrading, pv_sum_uniform
from techforecast.technologies.spec_base import MetricModelSpec, TechConfig, TechSpec


G_STC = 1000.0  # W/m^2


def pv_lcoe_mwh(metrics: Dict[str, float], exog: Dict[str, float], config: TechConfig, which: str) -> float:
    """Utility PV LCOE in $/MWh.

    Metrics expected:
      eta: module efficiency (fraction)
      module_price_per_W: $/Wdc
      degradation: fraction/year
      life: years

    Exog/config expected:
      discount_rate
      params: bos_area_cost_per_m2, bos_fixed_cost_per_Wdc, fom_per_kWac_yr,
              capacity_factor, dc_ac_ratio
    """
    eta = float(metrics["eta"])
    price_w = float(metrics["module_price_per_W"])
    d = float(metrics["degradation"])
    L = int(round(float(metrics["life"])))

    r = float(exog.get("discount_rate", config.discount_rate))
    bos_area = float(config.params.get("bos_area_cost_per_m2", 50.0))
    bos_fixed = float(config.params.get("bos_fixed_cost_per_Wdc", 0.30))
    fom = float(config.params.get("fom_per_kWac_yr", 15.0))
    cf = float(config.params.get("capacity_factor", 0.28))
    rho = float(config.params.get("dc_ac_ratio", 1.30))

    if eta <= 0 or eta >= 1.0:
        return float("inf")
    if price_w <= 0:
        return float("inf")
    if L <= 0:
        return float("inf")
    if cf <= 0:
        return float("inf")

    # area per Wdc at STC
    # area = 1/(eta*G_STC)
    bos_area_per_Wdc = bos_area / (eta * G_STC)  # $/Wdc

    total_dc_cost_per_Wdc = price_w + bos_fixed + bos_area_per_Wdc

    capex_per_kWac = rho * 1000.0 * total_dc_cost_per_Wdc

    A = pv_sum_uniform(r, L)  # sum of discount factors
    B = pv_sum_degrading(r, L, d)

    pv_cost = capex_per_kWac + fom * A
    pv_energy = 8760.0 * cf * B  # kWh per kWac

    if pv_energy <= 0:
        return float("inf")

    lcoe_per_kwh = pv_cost / pv_energy
    return 1000.0 * lcoe_per_kwh


def pv_penalty(metrics: Dict[str, float], exog: Dict[str, float], config: TechConfig, which: str) -> float:
    """Penalty in $/MWh capturing bankability/switching risk.

    Simple, transparent structure (user can replace):
      - If degradation above d_max => linear penalty
      - If life below L_min => linear penalty

    The same function is applied to incumbent and newtech; usually incumbent meets thresholds => ~0 penalty.
    """
    d = float(metrics["degradation"])
    L = float(metrics["life"])

    d_max = float(config.params.get("bankable_d_max", 0.007))
    L_min = float(config.params.get("bankable_L_min", 25.0))

    w_d = float(config.params.get("penalty_per_frac_d", 500.0))  # $/MWh per (absolute fraction) degradation above d_max
    w_L = float(config.params.get("penalty_per_year_short", 10.0))  # $/MWh per year short of L_min

    pen = 0.0
    if d > d_max:
        pen += w_d * (d - d_max)
    if L < L_min:
        pen += w_L * (L_min - L)

    # optional: early-stage newtech extra penalty
    if which == "newtech":
        pen += float(config.params.get("newtech_extra_penalty", 0.0))

    return pen


def pv_maturity(metrics: Dict[str, float], config: TechConfig, which: str) -> bool:
    """Maturity/bankability gate."""
    d = float(metrics["degradation"])
    L = float(metrics["life"])
    d_max = float(config.params.get("bankable_d_max", 0.007))
    L_min = float(config.params.get("bankable_L_min", 25.0))
    return (d <= d_max) and (L >= L_min)


def pv_requirements(targets: Dict[str, float], exog: Dict[str, float], config: TechConfig) -> Dict[str, float]:
    """Explicit inversion: max module price ($/Wdc) given target LCOE and assumed eta,d,life.

    Inputs (targets):
      lcoe_target_mwh: required LCOE threshold in $/MWh
      eta, degradation, life: assumed values (e.g., projected median at target year)

    Returns:
      module_price_per_W_max
      capex_per_kWac_max
    """
    lcoe_target = float(targets["lcoe_target_mwh"])
    eta = float(targets["eta"])
    d = float(targets["degradation"])
    L = int(round(float(targets["life"])))

    r = float(exog.get("discount_rate", config.discount_rate))
    bos_area = float(config.params.get("bos_area_cost_per_m2", 50.0))
    bos_fixed = float(config.params.get("bos_fixed_cost_per_Wdc", 0.30))
    fom = float(config.params.get("fom_per_kWac_yr", 15.0))
    cf = float(config.params.get("capacity_factor", 0.28))
    rho = float(config.params.get("dc_ac_ratio", 1.30))

    A = pv_sum_uniform(r, L)
    B = pv_sum_degrading(r, L, d)
    pv_energy = 8760.0 * cf * B
    capex_max = (lcoe_target / 1000.0) * pv_energy - fom * A

    # Solve CAPEX = rho*1000*(price_w + bos_fixed + bos_area/(eta*1000))
    if eta <= 0 or capex_max <= 0:
        return {"module_price_per_W_max": float("nan"), "capex_per_kWac_max": float("nan")}

    price_w_max = (capex_max / (rho * 1000.0)) - bos_fixed - bos_area / (eta * G_STC)
    return {
        "module_price_per_W_max": float(price_w_max),
        "capex_per_kWac_max": float(capex_max),
    }


def make_spec() -> TechSpec:
    metric_specs_inc = {
        "eta": MetricModelSpec(
            metric="eta",
            model_type="auto",
            x_col="year",
            value_col="value",
            logistic_bounds=((0.10, 0.15, 0.0, 1990.0), (0.26, 0.30, 1.0, 2050.0)),
            logistic_p0=(0.12, 0.25, 0.08, 2015.0),
            candidate_models=["logistic", "linear", "constant"],
            value_min=0.05,
            value_max=0.40,
            description="Module efficiency (fraction)",
        ),
        "module_price_per_W": MetricModelSpec(
            metric="module_price_per_W",
            model_type="auto",
            cum_col="cum_output",
            analogue_class="pv_module_price",
            candidate_models=["two_factor_learning", "learning_curve", "log_linear", "linear"],
            description="Module selling price $/Wdc",
        ),
        "degradation": MetricModelSpec(
            metric="degradation",
            model_type="auto",
            x_col="year",
            # Degradation improves (declines) and has a practical floor; use a decreasing logistic.
            logistic_bounds=((0.001, 0.006, -1.0, 1990.0), (0.004, 0.030, -0.001, 2050.0)),
            logistic_p0=(0.003, 0.012, -0.08, 2015.0),
            candidate_models=["logistic", "log_linear", "linear", "constant"],
            value_min=0.001,
            value_max=0.050,
            description="Annual degradation (fraction/year)",
        ),
        "life": MetricModelSpec(
            metric="life",
            model_type="constant",
            description="Warrantable life (years)",
            value_min=1.0,
            value_max=50.0,
        ),
    }

    metric_specs_new = {
        "eta": MetricModelSpec(
            metric="eta",
            model_type="auto",
            x_col="year",
            value_col="value",
            logistic_bounds=((0.12, 0.20, 0.0, 1990.0), (0.30, 0.40, 2.0, 2050.0)),
            logistic_p0=(0.15, 0.35, 0.15, 2026.0),
            candidate_models=["logistic", "linear", "constant"],
            value_min=0.05,
            value_max=0.50,
            description="Module efficiency (fraction)",
        ),
        "module_price_per_W": MetricModelSpec(
            metric="module_price_per_W",
            model_type="auto",
            cum_col="cum_output",
            analogue_class="pv_module_price",
            candidate_models=["two_factor_learning", "learning_curve", "log_linear", "linear"],
            description="Module selling price $/Wdc",
        ),
        "degradation": MetricModelSpec(
            metric="degradation",
            model_type="auto",
            x_col="year",
            logistic_bounds=((0.001, 0.010, -1.0, 1990.0), (0.008, 0.080, -0.001, 2050.0)),
            logistic_p0=(0.003, 0.040, -0.10, 2022.0),
            candidate_models=["logistic", "log_linear", "linear", "constant"],
            value_min=0.001,
            value_max=0.080,
            description="Annual degradation (fraction/year)",
        ),
        "life": MetricModelSpec(
            metric="life",
            model_type="auto",
            x_col="year",
            logistic_bounds=((5.0, 25.0, 0.001, 2010.0), (20.0, 50.0, 0.40, 2050.0)),
            logistic_p0=(10.0, 35.0, 0.10, 2032.0),
            candidate_models=["logistic", "linear", "constant"],
            value_min=1.0,
            value_max=50.0,
            description="Warrantable life (years)",
        ),
    }

    default_config = TechConfig(
        beta=5.0,  # higher => more price-sensitive adoption
        S_star=0.20,
        horizon_years=20,
        start_year=2026,
        inertia=0.6,
        pre_maturity_share_cap=0.01,
        discount_rate=0.08,
        params={
            "bos_area_cost_per_m2": 55.0,
            "bos_fixed_cost_per_Wdc": 0.30,
            "fom_per_kWac_yr": 15.0,
            "capacity_factor": 0.28,
            "dc_ac_ratio": 1.30,
            "bankable_d_max": 0.007,
            "bankable_L_min": 25.0,
            "penalty_per_frac_d": 600.0,
            "penalty_per_year_short": 12.0,
            "newtech_extra_penalty": 0.0,
        },
    )

    return TechSpec(
        key="pv_utility",
        name="Photovoltaics (Utility-scale)",
        segment="Utility PV new builds",
        metric_specs_incumbent=metric_specs_inc,
        metric_specs_newtech=metric_specs_new,
        default_config=default_config,
        tea_cost=pv_lcoe_mwh,
        penalty=pv_penalty,
        maturity=pv_maturity,
        requirements=pv_requirements,
        key_uncertainties=["degradation", "module_price_per_W", "life", "eta"],
    )

