from __future__ import annotations

import math
from typing import Dict

from techforecast.core.finance import crf
from techforecast.technologies.spec_base import MetricModelSpec, TechConfig, TechSpec

SEC_PER_YEAR = 365.0 * 24.0 * 3600.0


def ai_cost_per_million_tokens(metrics: Dict[str, float], exog: Dict[str, float], config: TechConfig, which: str) -> float:
    """Fully loaded cost in $ per 1e6 tokens served."""
    C_hw = float(metrics["hw_cost_per_device"])
    theta = float(metrics["throughput_tokens_per_s"])
    P_kW = float(metrics["power_kW"])

    r = float(exog.get("discount_rate", config.discount_rate))
    L = float(config.params.get("amort_life_years", 3.0))
    u = float(exog.get("utilization", config.params.get("utilization", 0.50)))
    p_e = float(exog.get("electricity_price_per_kWh", config.params.get("electricity_price_per_kWh", 0.12)))
    PUE = float(config.params.get("PUE", 1.25))

    C_ops = float(config.params.get("ops_cost_per_device_year", 2000.0))
    C_port = float(config.params.get("porting_cost_per_device", 0.0))
    L_port = float(config.params.get("porting_amort_years", 2.0))

    if C_hw <= 0 or theta <= 0 or P_kW <= 0 or u <= 0:
        return float("inf")

    hw_ann = crf(r, L) * C_hw
    port_ann = crf(r, L_port) * C_port if C_port > 0 else 0.0
    en_ann = P_kW * u * 8760.0 * p_e * PUE
    tokens_year = theta * u * SEC_PER_YEAR

    cost_per_token = (hw_ann + port_ann + C_ops + en_ann) / tokens_year
    return 1e6 * cost_per_token


def ai_penalty(metrics: Dict[str, float], exog: Dict[str, float], config: TechConfig, which: str) -> float:
    # Extra penalty in $/1e6 tokens (optional)
    if which == "newtech":
        return float(config.params.get("newtech_extra_penalty_per_million_tokens", 0.0))
    return 0.0


def ai_maturity(metrics: Dict[str, float], config: TechConfig, which: str) -> bool:
    # In practice, maturity is ecosystem/software readiness. Here treat as always mature.
    return True


def ai_requirements(targets: Dict[str, float], exog: Dict[str, float], config: TechConfig) -> Dict[str, float]:
    """Inversions for required throughput or max hardware cost given target $/1e6 tokens."""
    target = float(targets["cost_target_per_million_tokens"])
    C_hw = float(targets.get("hw_cost_per_device", 20000.0))
    P_kW = float(targets.get("power_kW", 1.0))

    r = float(exog.get("discount_rate", config.discount_rate))
    L = float(config.params.get("amort_life_years", 3.0))
    u = float(exog.get("utilization", config.params.get("utilization", 0.50)))
    p_e = float(exog.get("electricity_price_per_kWh", config.params.get("electricity_price_per_kWh", 0.12)))
    PUE = float(config.params.get("PUE", 1.25))

    C_ops = float(config.params.get("ops_cost_per_device_year", 2000.0))
    C_port = float(config.params.get("porting_cost_per_device", 0.0))
    L_port = float(config.params.get("porting_amort_years", 2.0))

    hw_ann = crf(r, L) * C_hw
    port_ann = crf(r, L_port) * C_port if C_port > 0 else 0.0
    en_ann = P_kW * u * 8760.0 * p_e * PUE

    # target = 1e6*(hw_ann+port_ann+C_ops+en_ann)/(theta*u*SEC_PER_YEAR)
    denom = (u * SEC_PER_YEAR) * (target / 1e6)
    theta_min = (hw_ann + port_ann + C_ops + en_ann) / denom if denom > 0 else float("nan")

    # Max C_hw given theta
    theta = float(targets.get("throughput_tokens_per_s", theta_min if math.isfinite(theta_min) else 1000.0))
    tokens_year = theta * u * SEC_PER_YEAR
    rhs = (target / 1e6) * tokens_year - (port_ann + C_ops + en_ann)
    C_hw_max = rhs / crf(r, L) if rhs > 0 else float("nan")

    return {"throughput_tokens_per_s_min": float(theta_min), "hw_cost_per_device_max": float(C_hw_max)}


def make_spec() -> TechSpec:
    metric_inc = {
        "hw_cost_per_device": MetricModelSpec(
            metric="hw_cost_per_device",
            model_type="auto",
            cum_col="cum_output",
            analogue_class="ai_accelerator_cost",
            candidate_models=["two_factor_learning", "learning_curve", "log_linear", "linear"],
            description="Hardware cost per device ($)",
        ),
        "throughput_tokens_per_s": MetricModelSpec(
            metric="throughput_tokens_per_s",
            model_type="auto",
            x_col="year",
            log_y=True,
            candidate_models=["log_linear", "linear", "constant"],
            description="Effective throughput (tokens/s)",
        ),
        "power_kW": MetricModelSpec(
            metric="power_kW",
            model_type="auto",
            x_col="year",
            log_y=False,
            candidate_models=["linear", "constant"],
            description="Average power draw (kW)",
        ),
    }

    metric_new = {
        "hw_cost_per_device": MetricModelSpec(
            metric="hw_cost_per_device",
            model_type="auto",
            cum_col="cum_output",
            analogue_class="ai_accelerator_cost",
            candidate_models=["two_factor_learning", "learning_curve", "log_linear", "linear"],
            description="Hardware cost per device ($)",
        ),
        "throughput_tokens_per_s": MetricModelSpec(
            metric="throughput_tokens_per_s",
            model_type="auto",
            x_col="year",
            log_y=True,
            candidate_models=["log_linear", "linear", "constant"],
            description="Effective throughput (tokens/s)",
        ),
        "power_kW": MetricModelSpec(
            metric="power_kW",
            model_type="auto",
            x_col="year",
            log_y=False,
            candidate_models=["linear", "constant"],
            description="Average power draw (kW)",
        ),
    }

    default_config = TechConfig(
        beta=0.30,
        S_star=0.25,
        horizon_years=10,
        start_year=2026,
        inertia=0.7,
        pre_maturity_share_cap=0.02,
        discount_rate=0.10,
        params={
            "amort_life_years": 3.0,
            "utilization": 0.55,
            "electricity_price_per_kWh": 0.12,
            "PUE": 1.25,
            "ops_cost_per_device_year": 2500.0,
            "porting_cost_per_device": 1500.0,
            "porting_amort_years": 2.0,
            "newtech_extra_penalty_per_million_tokens": 0.0,
        },
    )

    return TechSpec(
        key="ai_inference",
        name="AI Accelerators (Inference)",
        segment="Hyperscaler inference serving",
        metric_specs_incumbent=metric_inc,
        metric_specs_newtech=metric_new,
        default_config=default_config,
        tea_cost=ai_cost_per_million_tokens,
        penalty=ai_penalty,
        maturity=ai_maturity,
        requirements=ai_requirements,
        key_uncertainties=["throughput_tokens_per_s", "hw_cost_per_device", "power_kW"],
    )
