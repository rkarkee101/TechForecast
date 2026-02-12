from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Tuple

from techforecast.models.fitters import GaussianPrior


@dataclass
class MetricModelSpec:
    metric: str
    # Supported model types:
    #   - 'constant'
    #   - 'linear' (optionally log_y=True to fit log(y))
    #   - 'log_linear' (treated as a separate candidate in auto-selection; implemented via linear+log_y=True)
    #   - 'logistic'
    #   - 'learning_curve' (Wright): log(y)=a+b*log(Q)
    #   - 'two_factor_learning': log(y)=a+b*log(Q)+c*(t-t0)
    #   - 'auto' (data-driven selection among candidate_models or reasonable defaults)
    # model_type can be 'auto' to enable data-driven selection in prerun.
    model_type: str
    x_col: str = "year"
    value_col: str = "value"
    cum_col: str = "cum_output"
    log_y: bool = False  # for linear fits
    logistic_bounds: Optional[Tuple[Tuple[float, float, float, float], Tuple[float, float, float, float]]] = None
    logistic_p0: Optional[Tuple[float, float, float, float]] = None
    prior: Optional[GaussianPrior] = None
    # Optional analogue prior settings.
    # If prior is None and analogue_class is provided, prerun can learn a hierarchical
    # prior from an analogue library.
    analogue_class: Optional[str] = None
    use_analogue_prior: bool = True
    description: str = ""

    # --- Data-driven model selection (used when model_type='auto') ---
    # Candidate names supported:
    #   - 'constant'
    #   - 'linear'
    #   - 'log_linear'
    #   - 'logistic'
    #   - 'learning_curve'
    #   - 'two_factor_learning'
    # If candidate_models is None, prerun derives a sensible candidate set from
    # available columns (e.g., cum_output) and provided bounds (value_min/value_max).
    candidate_models: Optional[list[str]] = None

    # Rolling-origin CV minimum training size (test_size=1).
    auto_min_train: int = 5

    # Use AICc on the full dataset when CV is not feasible.
    auto_use_aicc_fallback: bool = True

    # --- Model averaging / stacking (used when model_type='auto') ---
    # Strategy options:
    #   - 'select'   : choose the single best candidate (classic model selection)
    #   - 'stacking' : optimize simplex weights to maximize out-of-sample
    #                 log predictive density (a.k.a. Bayesian stacking).
    #
    # In 'stacking' mode, the toolkit produces an *ensemble* model that samples
    # from candidate models according to the learned weights, propagating
    # model-form uncertainty into the final forecasts.
    auto_strategy: str = "stacking"

    # When stacking, restrict to the top_k candidates by CV score/AICc to avoid
    # noisy tiny weights from very weak candidates.
    auto_stack_top_k: int = 5

    # Drop candidates with weights below this threshold (after optimization) and
    # renormalize. 0 keeps all candidates.
    auto_stack_min_weight: float = 0.0

    # Optional entropy regularization strength for stacking. Small positive
    # values encourage weight diversity when data are scarce.
    auto_stack_entropy_reg: float = 0.0

    # If True, penalize candidate predictions outside [value_min, value_max] during selection.
    enforce_bounds_in_selection: bool = True

    # Optional hard bounds on metric values (applied during simulation).
    # These are *not* used during fitting; they are applied after prediction
    # to prevent physically impossible or TEA-breaking extrapolations.
    value_min: Optional[float] = None
    value_max: Optional[float] = None


@dataclass
class TechConfig:
    # Common adoption
    beta: float
    S_star: float
    horizon_years: int
    start_year: int
    inertia: float = 1.0  # 1.0 => no inertia (instant logit), <1 => sluggish adoption
    pre_maturity_share_cap: float = 0.0  # allow tiny niche share before maturity

    # Segment-wide finance/exogenous defaults (optional)
    discount_rate: float = 0.08

    # Additional parameters used by specific technologies
    params: Dict[str, float] = field(default_factory=dict)


@dataclass
class TechSpec:
    key: str
    name: str
    segment: str

    metric_specs_incumbent: Dict[str, MetricModelSpec]
    metric_specs_newtech: Dict[str, MetricModelSpec]

    default_config: TechConfig

    # Core hooks
    tea_cost: Callable[[Dict[str, float], Dict[str, float], TechConfig, str], float]
    penalty: Callable[[Dict[str, float], Dict[str, float], TechConfig, str], float]
    maturity: Callable[[Dict[str, float], TechConfig, str], bool]
    requirements: Callable[[Dict[str, float], Dict[str, float], TechConfig], Dict[str, float]]

    # Reporting helpers
    key_uncertainties: list[str] = field(default_factory=list)
