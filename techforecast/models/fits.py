from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple

import numpy as np


@dataclass
class ModelFit:
    model_type: str
    params_mean: List[float]
    params_cov: List[List[float]]
    sigma: float
    meta: Dict[str, object] = field(default_factory=dict)

    def sample_params(self, rng: np.random.Generator) -> np.ndarray:
        mean = np.asarray(self.params_mean, dtype=float)
        cov = np.asarray(self.params_cov, dtype=float)
        if mean.size == 1:
            sd = math.sqrt(float(cov[0, 0])) if float(cov[0, 0]) >= 0 else 0.0
            return np.array([rng.normal(mean[0], sd)], dtype=float)
        return rng.multivariate_normal(mean=mean, cov=cov)

    def to_dict(self) -> Dict[str, object]:
        return {
            "model_type": self.model_type,
            "params_mean": list(self.params_mean),
            "params_cov": [list(row) for row in self.params_cov],
            "sigma": float(self.sigma),
            "meta": self.meta,
        }

    @staticmethod
    def from_dict(d: Dict[str, object]) -> "ModelFit":
        return ModelFit(
            model_type=str(d["model_type"]),
            params_mean=[float(x) for x in d["params_mean"]],
            params_cov=[[float(x) for x in row] for row in d["params_cov"]],
            sigma=float(d.get("sigma", 0.0)),
            meta=dict(d.get("meta", {})),
        )
