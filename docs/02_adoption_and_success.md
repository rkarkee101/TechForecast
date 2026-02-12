# Adoption, success criteria, and threshold inversion

This toolkit is built around an explicit separation of concerns:

1. A **state vector** of a small number of forecasted metrics
2. A **TEA / generalized cost** mapping from metrics to a segment cost
3. A **market adoption** mapping from relative cost to market share

The goal is to make technology-forecast claims testable. Every result can be decomposed into:

- “What did we assume for progress?”
- “How did we map progress into economics?”
- “How did economics translate to adoption?”

## 2.1 Generalized cost

For each segment, define an incumbent cost and a new-technology cost:

- G_inc(t) = TEA_inc( m_inc(t), exog(t), cfg ) + penalty_inc( m_inc(t), exog(t), cfg )
- G_new(t) = TEA_new( m_new(t), exog(t), cfg ) + penalty_new( m_new(t), exog(t), cfg )

Where:

- m(t) is the metric state vector at time t (year)
- exog(t) are exogenous inputs (electricity price, discount rate, utilization, etc.)
- cfg are segment parameters (discount rate fallback, BOS cost assumptions, etc.)

The toolkit keeps the penalty explicit because in early markets the “economic” penalty can dominate (bankability, certification, system integration cost, supply risk, etc.).

## 2.2 Maturity gating

Some technologies cannot take large market share until they cross a “maturity” threshold (for example, PV must be bankable; batteries must meet minimum cycle life; electrolyzers must meet minimum stack life).

Each technology module defines a Boolean maturity predicate:

- mature_new(t) = maturity( m_new(t), cfg )

If the new technology is not mature, the adoption share is capped:

- share_target(t) = min( share_logit(t), share_cap_pre_maturity )

This prevents unrealistic early dominance when laboratory performance looks good but practical constraints are not met.

## 2.3 Adoption model

The core adoption model is a two-choice logit mapping based on the generalized cost gap:

- deltaG(t) = G_new(t) - G_inc(t)
- share_logit(t) = 1 / (1 + exp( beta * deltaG(t) ))

Interpretation:

- beta > 0 controls price sensitivity (higher beta means smaller cost advantages are required for adoption)
- If G_new is much larger than G_inc, share approaches 0
- If G_new is much smaller than G_inc, share approaches 1

To represent real-world deployment inertia (contracts, qualification cycles, supply-chain ramp), the simulated share uses a first-order lag:

- share(t) = share(t-1) + inertia * (share_target(t) - share(t-1))

Where inertia in (0,1] controls how fast adoption can move.

## 2.4 Success criteria

The toolkit reports two time-to-event outcomes (per Monte Carlo sample):

1. **Parity**: first year when the new technology is mature and G_new(t) <= G_inc(t)
2. **Success**: first year when the new technology is mature and share(t) >= S_star

S_star is a user-set “meaningful penetration” threshold (for example 0.20 for 20% share).

## 2.5 Explicit inversion inequality for “success”

Because the logit formula is explicit, you can invert it analytically to obtain a generalized-cost threshold.

Starting from:

- share_logit = 1 / (1 + exp(beta * (G_new - G_inc)))

Solve for the condition share_logit >= S_star.

Algebra gives:

- G_new - G_inc <= Delta
- Delta = (1 / beta) * ln( (1 - S_star) / S_star )

Key properties:

- Delta is negative if S_star > 0.5 (you need to be cheaper than the incumbent to take more than half share)
- Delta approaches +infinity as S_star -> 0 (trivially easy)
- Delta approaches -infinity as S_star -> 1 (essentially impossible)

The `postrun` report computes this Delta and defines a “success-cost threshold”:

- G_new_required(t) = G_inc(t) + Delta

This is not a full closed-form success condition once inertia and maturity gating are included, but it is a highly informative approximation and provides a clear target for parameter-threshold calculations.

## 2.6 From generalized-cost thresholds to metric thresholds

To turn cost thresholds into “what does the technology need to achieve?”, each technology module implements a `requirements()` function:

- requirements( targets, exog, cfg ) -> dict of metric thresholds

The pattern is:

1. Choose a target generalized cost (either parity G_inc or success threshold G_inc + Delta)
2. Hold most metrics at a reference value (often the median projected value at that year)
3. Solve analytically (or semi-analytically) for the remaining metric(s)

Examples:

- PV: solve for a maximum module price given a target LCOE, while using projected degradation and life
- Batteries: solve for a minimum cycle life and/or maximum pack cost to hit a target $/km
- Electrolyzers: solve for a maximum CAPEX/kW given target $/kg H2

Because these inversions are technology-specific, the logic lives in the technology modules. The toolkit keeps the *method* universal: “invert the TEA function against a target cost threshold.”
