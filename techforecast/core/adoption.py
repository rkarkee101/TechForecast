from __future__ import annotations

import math


def logit_share(delta_cost: float, beta: float) -> float:
    """Logit share for new tech, given delta_cost = G_new - G_inc.

    S = 1/(1+exp(beta*(G_new-G_inc)))

    beta > 0 => higher costs reduce share.
    """
    x = beta * delta_cost
    # numerical stability
    if x > 60:
        return 0.0
    if x < -60:
        return 1.0
    return 1.0 / (1.0 + math.exp(x))


def share_delta_for_target(S_star: float, beta: float) -> float:
    """Delta term such that if G_new <= G_inc + Delta, then share >= S_star.

    Starting from S = 1/(1+exp(beta*(G_new-G_inc)))

    Solve for (G_new-G_inc):
      G_new - G_inc <= (1/beta) * ln((1-S)/S)

    This returned Delta is the RHS.
    """
    if not (0.0 < S_star < 1.0):
        raise ValueError("S_star must be in (0,1)")
    if beta <= 0:
        raise ValueError("beta must be positive")
    return (1.0 / beta) * math.log((1.0 - S_star) / S_star)
