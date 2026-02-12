from __future__ import annotations

from techforecast.technologies.spec_base import TechSpec

from techforecast.technologies.pv_utility import make_spec as pv_utility_spec
from techforecast.technologies.battery_ev import make_spec as battery_ev_spec
from techforecast.technologies.electrolyzer_ammonia import make_spec as electrolyzer_spec
from techforecast.technologies.ccs_cement import make_spec as ccs_spec
from techforecast.technologies.ai_inference import make_spec as ai_spec
from techforecast.technologies.quantum_ft import make_spec as quantum_spec
from techforecast.technologies.hts_magnet import make_spec as hts_spec


def get_tech_spec(tech: str) -> TechSpec:
    registry = {
        "pv_utility": pv_utility_spec(),
        "battery_ev": battery_ev_spec(),
        "electrolyzer_ammonia": electrolyzer_spec(),
        "ccs_cement": ccs_spec(),
        "ai_inference": ai_spec(),
        "quantum_ft": quantum_spec(),
        "hts_magnet": hts_spec(),
    }
    if tech not in registry:
        raise KeyError(f"Unknown technology key: {tech}. Available: {sorted(registry.keys())}")
    return registry[tech]
