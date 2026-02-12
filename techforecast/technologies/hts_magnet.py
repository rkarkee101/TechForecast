from __future__ import annotations

from typing import Dict

from techforecast.technologies.spec_base import MetricModelSpec, TechConfig, TechSpec


def hts_cost_per_Tm(metrics: Dict[str, float], exog: Dict[str, float], config: TechConfig, which: str) -> float:
    """Cost per Tesla-meter delivered ($/T·m)."""
    c_cond = float(metrics["conductor_cost_per_kAm"])
    J_e = float(metrics["J_e_A_per_mm2"])

    k0 = float(config.params.get("k0_geom", 50000.0))  # geometry factor: (kA·m * A/mm2)/T·m
    other = float(config.params.get("other_cost_per_Tm", 20000.0))

    if c_cond <= 0 or J_e <= 0:
        return float("inf")

    kappa_geom = k0 / J_e
    return kappa_geom * c_cond + other


def hts_penalty(metrics: Dict[str, float], exog: Dict[str, float], config: TechConfig, which: str) -> float:
    if which == "newtech":
        return float(config.params.get("newtech_extra_penalty_per_Tm", 0.0))
    return 0.0


def hts_maturity(metrics: Dict[str, float], config: TechConfig, which: str) -> bool:
    # Mature if J_e meets minimum and conductor cost meets max
    J_e_min = float(config.params.get("J_e_min", 400.0))
    c_max = float(config.params.get("conductor_cost_max", 150.0))
    return float(metrics["J_e_A_per_mm2"]) >= J_e_min and float(metrics["conductor_cost_per_kAm"]) <= c_max


def hts_requirements(targets: Dict[str, float], exog: Dict[str, float], config: TechConfig) -> Dict[str, float]:
    """Inversion for max conductor cost given target $/T·m and assumed J_e."""
    target_cost = float(targets["cost_target_per_Tm"])
    J_e = float(targets["J_e_A_per_mm2"])

    k0 = float(config.params.get("k0_geom", 50000.0))
    other = float(config.params.get("other_cost_per_Tm", 20000.0))

    kappa = k0 / J_e if J_e > 0 else float("nan")
    c_max = (target_cost - other) / kappa if kappa > 0 else float("nan")
    return {"conductor_cost_per_kAm_max": float(c_max)}


def make_spec() -> TechSpec:
    metric_inc = {
        "conductor_cost_per_kAm": MetricModelSpec(
            metric="conductor_cost_per_kAm",
            model_type="auto",
            cum_col="cum_output",
            analogue_class="hts_conductor_cost",
            candidate_models=["two_factor_learning", "learning_curve", "log_linear", "linear"],
            description="Conductor cost ($/kA·m)",
        ),
        "J_e_A_per_mm2": MetricModelSpec(
            metric="J_e_A_per_mm2",
            model_type="auto",
            x_col="year",
            # Current density tends to saturate (materials/architecture limits).
            logistic_bounds=((150.0, 500.0, 0.0, 1995.0), (450.0, 1500.0, 0.50, 2050.0)),
            logistic_p0=(250.0, 900.0, 0.08, 2028.0),
            candidate_models=["logistic", "log_linear", "linear", "constant"],
            value_min=50.0,
            value_max=5000.0,
            description="Engineering current density (A/mm^2)",
        ),
    }

    metric_new = {
        "conductor_cost_per_kAm": MetricModelSpec(
            metric="conductor_cost_per_kAm",
            model_type="auto",
            cum_col="cum_output",
            analogue_class="hts_conductor_cost",
            candidate_models=["two_factor_learning", "learning_curve", "log_linear", "linear"],
            description="Conductor cost ($/kA·m)",
        ),
        "J_e_A_per_mm2": MetricModelSpec(
            metric="J_e_A_per_mm2",
            model_type="auto",
            x_col="year",
            logistic_bounds=((100.0, 400.0, 0.0, 2000.0), (350.0, 1800.0, 0.70, 2050.0)),
            logistic_p0=(200.0, 1100.0, 0.10, 2032.0),
            candidate_models=["logistic", "log_linear", "linear", "constant"],
            value_min=50.0,
            value_max=5000.0,
            description="Engineering current density (A/mm^2)",
        ),
    }

    default_config = TechConfig(
        beta=0.0002,
        S_star=0.20,
        horizon_years=15,
        start_year=2026,
        inertia=0.6,
        pre_maturity_share_cap=0.02,
        discount_rate=0.10,
        params={
            "k0_geom": 50000.0,
            "other_cost_per_Tm": 20000.0,
            "J_e_min": 400.0,
            "conductor_cost_max": 150.0,
            "newtech_extra_penalty_per_Tm": 0.0,
        },
    )

    return TechSpec(
        key="hts_magnet",
        name="High-Temperature Superconductors",
        segment="HTS conductor in high-field magnets",
        metric_specs_incumbent=metric_inc,
        metric_specs_newtech=metric_new,
        default_config=default_config,
        tea_cost=hts_cost_per_Tm,
        penalty=hts_penalty,
        maturity=hts_maturity,
        requirements=hts_requirements,
        key_uncertainties=["conductor_cost_per_kAm", "J_e_A_per_mm2"],
    )
