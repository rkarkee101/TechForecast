from __future__ import annotations

import math
from typing import Dict

from techforecast.technologies.spec_base import MetricModelSpec, TechConfig, TechSpec

SEC_PER_YEAR = 365.0 * 24.0 * 3600.0


def _code_distance(p_phys: float, p_L: float, p_th: float, A: float) -> float:
    """Approximate surface-code-like distance solving p_L = A*(p_phys/p_th)^((d+1)/2)."""
    if p_phys <= 0 or p_L <= 0:
        return float("inf")
    if p_phys >= p_th:
        return float("inf")
    # Solve for d
    num = math.log(p_L / A)
    den = math.log(p_phys / p_th)
    d = 2.0 * (num / den) - 1.0
    return max(d, 1.0)


def quantum_cost_per_instance(metrics: Dict[str, float], exog: Dict[str, float], config: TechConfig, which: str) -> float:
    """Cost per solved instance for a defined fault-tolerant task."""
    p_phys = float(metrics["p_phys"])
    tau_phys = float(metrics["tau_phys_s"])
    N_phys = float(metrics["N_phys"])
    A_sys = float(metrics["annual_cost_usd"])

    u = float(exog.get("uptime", config.params.get("uptime", 0.60)))

    # Task constants
    Q_L = float(config.params.get("Q_L", 200.0))
    G_L = float(config.params.get("G_L", 1e9))
    eps = float(config.params.get("epsilon", 0.01))

    # Code constants
    p_th = float(config.params.get("p_th", 1e-2))
    A = float(config.params.get("A", 0.1))
    kappa = float(config.params.get("kappa", 2.0))
    alpha = float(config.params.get("alpha", 1.0))

    p_L = eps / G_L
    d = _code_distance(p_phys, p_L, p_th, A)
    if not math.isfinite(d):
        return float("inf")

    # feasibility
    N_req = kappa * (d ** 2) * Q_L
    if N_phys < N_req:
        return float("inf")

    T_inst = G_L * alpha * d * tau_phys
    if T_inst <= 0 or u <= 0:
        return float("inf")

    # cost per instance
    return (A_sys * T_inst) / (u * SEC_PER_YEAR)


def quantum_penalty(metrics: Dict[str, float], exog: Dict[str, float], config: TechConfig, which: str) -> float:
    # Optional additive penalty (e.g., integration cost per instance)
    if which == "newtech":
        return float(config.params.get("newtech_extra_penalty_per_instance", 0.0))
    return 0.0


def quantum_maturity(metrics: Dict[str, float], config: TechConfig, which: str) -> bool:
    # Mature if it can actually run the defined task (feasible)
    c = quantum_cost_per_instance(metrics, exog={}, config=config, which=which)
    return math.isfinite(c)


def quantum_requirements(targets: Dict[str, float], exog: Dict[str, float], config: TechConfig) -> Dict[str, float]:
    """Inversions for target cost per instance.

    Inputs (targets):
      cost_target_per_instance
      tau_phys_s, annual_cost_usd

    Returns:
      d_max
      p_phys_max (given code model)
      N_phys_min (given d_max)
    """
    cost_target = float(targets["cost_target_per_instance"])
    tau_phys = float(targets["tau_phys_s"])
    A_sys = float(targets["annual_cost_usd"])

    u = float(exog.get("uptime", config.params.get("uptime", 0.60)))

    Q_L = float(config.params.get("Q_L", 200.0))
    G_L = float(config.params.get("G_L", 1e9))
    eps = float(config.params.get("epsilon", 0.01))

    p_th = float(config.params.get("p_th", 1e-2))
    A = float(config.params.get("A", 0.1))
    kappa = float(config.params.get("kappa", 2.0))
    alpha = float(config.params.get("alpha", 1.0))

    p_L = eps / G_L

    # cost_target >= A_sys*G_L*alpha*d*tau / (u*sec_y) => d <= d_max
    denom = A_sys * G_L * alpha * tau_phys
    d_max = (cost_target * u * SEC_PER_YEAR) / denom if denom > 0 else float("nan")

    # derive p_phys_max from p_L = A*(p_phys/p_th)^((d+1)/2)
    if not math.isfinite(d_max) or d_max <= 0:
        p_phys_max = float("nan")
    else:
        p_phys_max = p_th * (p_L / A) ** (2.0 / (d_max + 1.0))

    N_phys_min = kappa * (max(d_max, 1.0) ** 2) * Q_L if math.isfinite(d_max) else float("nan")

    return {"d_max": float(d_max), "p_phys_max": float(p_phys_max), "N_phys_min": float(N_phys_min)}


def make_spec() -> TechSpec:
    metric_inc = {
        "p_phys": MetricModelSpec(metric="p_phys", model_type="auto", x_col="year", log_y=True, candidate_models=["log_linear", "linear", "constant"], analogue_class="quantum_platform_progress", value_min=1e-8, value_max=0.2, description="Physical error rate"),
        "tau_phys_s": MetricModelSpec(metric="tau_phys_s", model_type="auto", x_col="year", log_y=True, candidate_models=["log_linear", "linear", "constant"], analogue_class="quantum_platform_progress", value_min=1e-9, value_max=10.0, description="Cycle time (s)"),
        "N_phys": MetricModelSpec(metric="N_phys", model_type="auto", x_col="year", log_y=True, candidate_models=["log_linear", "linear", "constant"], analogue_class="quantum_platform_progress", value_min=1.0, value_max=1e12, description="Physical qubit count"),
        "annual_cost_usd": MetricModelSpec(metric="annual_cost_usd", model_type="auto", x_col="year", log_y=True, candidate_models=["log_linear", "linear", "constant"], analogue_class="quantum_platform_progress", value_min=1e3, value_max=1e12, description="Annualized system cost ($/yr)"),
    }

    metric_new = {
        "p_phys": MetricModelSpec(metric="p_phys", model_type="auto", x_col="year", log_y=True, candidate_models=["log_linear", "linear", "constant"], analogue_class="quantum_platform_progress", value_min=1e-8, value_max=0.2, description="Physical error rate"),
        "tau_phys_s": MetricModelSpec(metric="tau_phys_s", model_type="auto", x_col="year", log_y=True, candidate_models=["log_linear", "linear", "constant"], analogue_class="quantum_platform_progress", value_min=1e-9, value_max=10.0, description="Cycle time (s)"),
        "N_phys": MetricModelSpec(metric="N_phys", model_type="auto", x_col="year", log_y=True, candidate_models=["log_linear", "linear", "constant"], analogue_class="quantum_platform_progress", value_min=1.0, value_max=1e12, description="Physical qubit count"),
        "annual_cost_usd": MetricModelSpec(metric="annual_cost_usd", model_type="auto", x_col="year", log_y=True, candidate_models=["log_linear", "linear", "constant"], analogue_class="quantum_platform_progress", value_min=1e3, value_max=1e12, description="Annualized system cost ($/yr)"),
    }

    default_config = TechConfig(
        beta=0.8,
        S_star=0.05,
        horizon_years=15,
        start_year=2026,
        inertia=0.8,
        pre_maturity_share_cap=0.0,
        discount_rate=0.12,
        params={
            "uptime": 0.60,
            # Task definition (illustrative)
            "Q_L": 200.0,
            "G_L": 1e9,
            "epsilon": 0.01,
            # Code constants (illustrative)
            "p_th": 1e-2,
            "A": 0.1,
            "kappa": 2.0,
            "alpha": 1.0,
            "newtech_extra_penalty_per_instance": 0.0,
        },
    )

    return TechSpec(
        key="quantum_ft",
        name="Quantum Computing (Fault-tolerant)",
        segment="Fault-tolerant, defined chemistry task",
        metric_specs_incumbent=metric_inc,
        metric_specs_newtech=metric_new,
        default_config=default_config,
        tea_cost=quantum_cost_per_instance,
        penalty=quantum_penalty,
        maturity=quantum_maturity,
        requirements=quantum_requirements,
        key_uncertainties=["p_phys", "N_phys", "tau_phys_s", "annual_cost_usd"],
    )
