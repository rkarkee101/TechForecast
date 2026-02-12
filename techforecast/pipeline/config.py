from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Dict

import yaml

from techforecast.technologies.spec_base import TechConfig


def load_config_override(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError("config_override.yaml must parse to a dict")
    return data


def apply_override(cfg: TechConfig, override: Dict[str, Any]) -> TechConfig:
    """Apply a shallow override to TechConfig.

    Supported keys:
      beta, S_star, horizon_years, start_year, inertia, pre_maturity_share_cap, discount_rate
      params: dict merged into cfg.params
    """
    fields = {
        "beta": cfg.beta,
        "S_star": cfg.S_star,
        "horizon_years": cfg.horizon_years,
        "start_year": cfg.start_year,
        "inertia": cfg.inertia,
        "pre_maturity_share_cap": cfg.pre_maturity_share_cap,
        "discount_rate": cfg.discount_rate,
    }
    for k in list(fields.keys()):
        if k in override:
            fields[k] = float(override[k]) if k not in {"horizon_years", "start_year"} else int(override[k])

    new_params = dict(cfg.params)
    if "params" in override and isinstance(override["params"], dict):
        for pk, pv in override["params"].items():
            try:
                new_params[pk] = float(pv)
            except Exception:
                # allow non-floats if user wants strings etc
                new_params[pk] = pv

    return TechConfig(
        beta=fields["beta"],
        S_star=fields["S_star"],
        horizon_years=fields["horizon_years"],
        start_year=fields["start_year"],
        inertia=fields["inertia"],
        pre_maturity_share_cap=fields["pre_maturity_share_cap"],
        discount_rate=fields["discount_rate"],
        params=new_params,
    )
