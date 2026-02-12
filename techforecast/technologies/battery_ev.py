from __future__ import annotations

import math
from typing import Dict

from techforecast.core.finance import pv_factor, pv_sum_uniform
from techforecast.technologies.spec_base import MetricModelSpec, TechConfig, TechSpec


def battery_lcod_dollars_per_km(metrics: Dict[str, float], exog: Dict[str, float], config: TechConfig, which: str) -> float:
    """Levelized cost of driving (battery+electricity) in $/km.

    Metrics expected:
      pack_cost_per_kWh: $/kWh
      cycle_life: cycles to EOL at representative duty cycle

    Config params expected:
      E_pack_kWh, dod, kWh_per_km, charge_efficiency, annual_km, life_years
    """
    c_pack = float(metrics["pack_cost_per_kWh"])
    N_cyc = float(metrics["cycle_life"])

    E_pack = float(config.params.get("E_pack_kWh", 70.0))
    dod = float(config.params.get("dod", 0.8))
    e_kwh_per_km = float(config.params.get("kWh_per_km", 0.18))
    eta_chg = float(config.params.get("charge_efficiency", 0.90))
    K_yr = float(config.params.get("annual_km", 15000.0))
    L = int(round(float(config.params.get("vehicle_life_years", 10.0))))

    r = float(exog.get("discount_rate", config.discount_rate))
    p_e = float(exog.get("electricity_price_per_kWh", config.params.get("electricity_price_per_kWh", 0.15)))

    if c_pack <= 0 or N_cyc <= 0 or E_pack <= 0 or e_kwh_per_km <= 0 or K_yr <= 0 or L <= 0:
        return float("inf")

    K_tot = L * K_yr
    K_batt = (E_pack * dod * N_cyc) / e_kwh_per_km
    if K_batt <= 0:
        return float("inf")

    n_packs = int(math.ceil(K_tot / K_batt))
    n_packs = max(n_packs, 1)

    C_pack = c_pack * E_pack

    # Replacement times (years) approx based on km fraction
    t_list = []
    for i in range(n_packs):
        t_i = i * (K_batt / K_yr)
        t_list.append(float(t_i))

    pv_pack = 0.0
    for t_i in t_list:
        pv_pack += C_pack * pv_factor(r, t_i)

    pv_km = 0.0
    for t in range(1, L + 1):
        pv_km += K_yr * pv_factor(r, float(t))

    # Electricity per km from grid
    grid_kwh_per_km = e_kwh_per_km / eta_chg
    pv_elec = 0.0
    for t in range(1, L + 1):
        pv_elec += (K_yr * grid_kwh_per_km * p_e) * pv_factor(r, float(t))

    return (pv_pack + pv_elec) / pv_km


def battery_penalty(metrics: Dict[str, float], exog: Dict[str, float], config: TechConfig, which: str) -> float:
    """Penalty $/km for safety/qualification risk."""
    # Simple: if below required cycle life, add penalty, and extra penalty for newtech
    N_cyc = float(metrics["cycle_life"])
    N_req = float(config.params.get("qualified_cycle_life_min", 1500.0))
    w = float(config.params.get("penalty_per_missing_cycle", 1e-6))  # $/km per missing cycle
    pen = 0.0
    if N_cyc < N_req:
        pen += w * (N_req - N_cyc)
    if which == "newtech":
        pen += float(config.params.get("newtech_extra_penalty_per_km", 0.0))
    return pen


def battery_maturity(metrics: Dict[str, float], config: TechConfig, which: str) -> bool:
    N_cyc = float(metrics["cycle_life"])
    N_req = float(config.params.get("qualified_cycle_life_min", 1500.0))
    return N_cyc >= N_req


def battery_requirements(targets: Dict[str, float], exog: Dict[str, float], config: TechConfig) -> Dict[str, float]:
    """Explicit inversions.

    Inputs (targets):
      lcod_target_per_km
      cycle_life (assumed)

    Returns:
      pack_cost_per_kWh_max
      cycle_life_min_no_replacement
    """
    lcod_target = float(targets["lcod_target_per_km"])
    N_cyc = float(targets.get("cycle_life", config.params.get("cycle_life", 2000.0)))

    E_pack = float(config.params.get("E_pack_kWh", 70.0))
    dod = float(config.params.get("dod", 0.8))
    e_kwh_per_km = float(config.params.get("kWh_per_km", 0.18))
    eta_chg = float(config.params.get("charge_efficiency", 0.90))
    K_yr = float(config.params.get("annual_km", 15000.0))
    L = int(round(float(config.params.get("vehicle_life_years", 10.0))))

    r = float(exog.get("discount_rate", config.discount_rate))
    p_e = float(exog.get("electricity_price_per_kWh", config.params.get("electricity_price_per_kWh", 0.15)))

    # Gate: minimum cycles to avoid replacement
    K_tot = L * K_yr
    cycle_life_min_no_repl = (K_tot * e_kwh_per_km) / (E_pack * dod)

    # Compute PV_km and PV_elec (do not depend on pack cost)
    pv_km = sum(K_yr * pv_factor(r, float(t)) for t in range(1, L + 1))
    grid_kwh_per_km = e_kwh_per_km / eta_chg
    pv_elec = sum((K_yr * grid_kwh_per_km * p_e) * pv_factor(r, float(t)) for t in range(1, L + 1))

    # Now pack cost constraint: pv_pack <= lcod_target*pv_km - pv_elec
    rhs = lcod_target * pv_km - pv_elec
    if rhs <= 0:
        pack_cost_max = float("nan")
    else:
        # Determine how many packs under assumed cycle life
        K_batt = (E_pack * dod * N_cyc) / e_kwh_per_km
        n_packs = int(math.ceil(K_tot / K_batt))
        n_packs = max(n_packs, 1)
        t_list = [i * (K_batt / K_yr) for i in range(n_packs)]
        disc_sum = sum(pv_factor(r, float(t_i)) for t_i in t_list)
        # rhs = (pack_cost_per_kWh*E_pack)*disc_sum
        pack_cost_max = rhs / (E_pack * disc_sum)

    return {
        "pack_cost_per_kWh_max": float(pack_cost_max),
        "cycle_life_min_no_replacement": float(cycle_life_min_no_repl),
    }


def make_spec() -> TechSpec:
    metric_inc = {
        "pack_cost_per_kWh": MetricModelSpec(
            metric="pack_cost_per_kWh",
            model_type="auto",
            cum_col="cum_output",
            analogue_class="battery_pack_cost",
            candidate_models=["two_factor_learning", "learning_curve", "log_linear", "linear"],
            description="Pack cost ($/kWh)",
        ),
        "cycle_life": MetricModelSpec(
            metric="cycle_life",
            model_type="auto",
            x_col="year",
            logistic_bounds=((200.0, 2000.0, 0.0, 1995.0), (1500.0, 8000.0, 0.50, 2050.0)),
            logistic_p0=(800.0, 4000.0, 0.12, 2020.0),
            candidate_models=["logistic", "log_linear", "linear", "constant"],
            value_min=50.0,
            value_max=20000.0,
            description="Cycle life (cycles)",
        ),
    }

    metric_new = {
        "pack_cost_per_kWh": MetricModelSpec(
            metric="pack_cost_per_kWh",
            model_type="auto",
            cum_col="cum_output",
            analogue_class="battery_pack_cost",
            candidate_models=["two_factor_learning", "learning_curve", "log_linear", "linear"],
            description="Pack cost ($/kWh)",
        ),
        "cycle_life": MetricModelSpec(
            metric="cycle_life",
            model_type="auto",
            x_col="year",
            logistic_bounds=((50.0, 1000.0, 0.0, 2000.0), (900.0, 12000.0, 0.60, 2050.0)),
            logistic_p0=(300.0, 6000.0, 0.18, 2028.0),
            candidate_models=["logistic", "log_linear", "linear", "constant"],
            value_min=50.0,
            value_max=20000.0,
            description="Cycle life (cycles)",
        ),
    }

    default_config = TechConfig(
        beta=15.0,
        S_star=0.15,
        horizon_years=18,
        start_year=2026,
        inertia=0.5,
        pre_maturity_share_cap=0.005,
        discount_rate=0.08,
        params={
            "E_pack_kWh": 70.0,
            "dod": 0.8,
            "kWh_per_km": 0.18,
            "charge_efficiency": 0.90,
            "annual_km": 15000.0,
            "vehicle_life_years": 10.0,
            "electricity_price_per_kWh": 0.15,
            "qualified_cycle_life_min": 1500.0,
            "penalty_per_missing_cycle": 2e-6,
            "newtech_extra_penalty_per_km": 0.0,
        },
    )

    return TechSpec(
        key="battery_ev",
        name="Batteries (Passenger EV pack)",
        segment="Passenger EV mainstream packs",
        metric_specs_incumbent=metric_inc,
        metric_specs_newtech=metric_new,
        default_config=default_config,
        tea_cost=battery_lcod_dollars_per_km,
        penalty=battery_penalty,
        maturity=battery_maturity,
        requirements=battery_requirements,
        key_uncertainties=["pack_cost_per_kWh", "cycle_life"],
    )
