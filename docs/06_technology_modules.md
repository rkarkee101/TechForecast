# Included technology modules

This toolkit ships with several example modules. Each module defines:

- a minimal metric state vector
- progress models (including analogue classes for priors)
- a TEA mapping from metrics to generalized cost
- a maturity gate and requirement inversion

The examples are intentionally simplified. Replace the dummy input data with real datasets for decision-grade use.

## 6.1 Utility-scale photovoltaics (`pv_utility`)

### Minimum state vector

Incumbent and newtech use the same metric names:

- `eta` — module efficiency (fraction)
- `module_price_per_W` — module selling price ($/Wdc)
- `degradation` — annual degradation fraction
- `life` — bankable life (years)

### Progress models

- `eta`: logistic saturation with bounds
- `module_price_per_W`: two-factor learning, log(y) = a + b log(Q) + c(t-t0)
- `degradation`: decreasing logistic (bounded away from zero)
- `life`: incumbent is constant; newtech uses a logistic saturation

Analogue class for module price: `pv_module_price`.

### TEA (generalized cost)

Generalized cost is LCOE in $/MWh. The TEA includes:

- CAPEX = module_cost + BOS costs (area-dependent and fixed components)
- annual energy from capacity factor and DC/AC ratio
- degradation and life via present value of output

The TEA implementation is in `techforecast/technologies/pv_utility.py`.

### Maturity and requirements

Maturity requires the newtech to meet bankability constraints on degradation and life.

Requirements inversion returns thresholds such as:

- maximum bankable degradation rate
- minimum life
- maximum module price for a chosen cost target

## 6.2 EV battery packs (`battery_ev`)

### Minimum state vector

- `pack_cost_per_kWh` — pack cost ($/kWh)
- `cycle_life` — cycles to end-of-life

### Progress models

- `pack_cost_per_kWh`: two-factor learning, analogue class `battery_pack_cost`
- `cycle_life`: logistic saturation (cycles improve but do not grow without bound)

### TEA

Generalized cost is levelized cost of driving ($/km), using:

- amortized pack replacement cost based on cycle life and annual kilometers
- electricity cost per km

### Maturity and requirements

Maturity enforces a minimum qualified cycle life.

Requirements inversion provides:

- minimum cycle life for a target $/km
- maximum pack cost for a target $/km (given cycle life)

## 6.3 Electrolyzers for ammonia (`electrolyzer_ammonia`)

### Minimum state vector

- `capex_per_kW` — installed CAPEX ($/kW)
- `kWh_per_kg` — electricity consumption (kWh/kg H2)
- `stack_life_hours` — stack life (hours)

### Progress models

- `capex_per_kW`: two-factor learning, analogue class `electrolyzer_capex`
- `kWh_per_kg`: decreasing logistic (bounded by a practical floor)
- `stack_life_hours`: logistic saturation

### TEA

Generalized cost is LCOH ($/kg H2), using:

- annualized CAPEX
- electricity cost and utilization
- stack replacement based on stack life

### Maturity and requirements

Maturity requires a minimum stack life.

Requirements inversion provides:

- maximum CAPEX/kW for a target $/kg
- maximum kWh/kg for a target $/kg (given CAPEX)

## 6.4 Cement CCS (`ccs_cement`)

### Minimum state vector

- `capex_per_tpy` — CAPEX per tCO2/year capacity ($/tpy)
- `electricity_kWh_per_t` — electricity intensity (kWh/tCO2)
- `heat_GJ_per_t` — heat intensity (GJ/tCO2)

### Progress models

- `capex_per_tpy`: two-factor learning, analogue class `ccs_capture_capex`
- electricity/heat intensities: decreasing logistics with floors

### TEA

Generalized cost is $/tCO2 captured, using:

- annualized CAPEX
- energy costs
- fixed O&M per tpy
- optional transport and storage cost (exogenous)

### Maturity and requirements

Maturity is treated as always true in the example.

Requirements inversion provides:

- maximum CAPEX/tpy for a target $/t

## 6.5 AI inference hardware (`ai_inference`)

### Minimum state vector

- `hw_cost_per_device` — accelerator device cost ($)
- `throughput_tokens_per_s` — throughput (tokens/s)
- `power_kW` — device power (kW)

### Progress models

- `hw_cost_per_device`: two-factor learning, analogue class `ai_accelerator_cost`
- throughput: log-linear trend
- power: linear trend

### TEA

Generalized cost is $ per 1e6 tokens, using:

- annualized hardware cost
- operations cost
- electricity cost (with PUE)
- utilization

### Maturity and requirements

Maturity is treated as always true in the example; penalties can represent ecosystem readiness.

Requirements inversion provides:

- minimum throughput for a target $/1e6 tokens
- maximum hardware cost for a target $/1e6 tokens (given throughput)

## 6.6 Fault-tolerant quantum computing (`quantum_ft`)

### Minimum state vector

- `p_phys` — physical error rate
- `tau_phys_s` — cycle time (s)
- `N_phys` — physical qubit count
- `annual_cost_usd` — annualized system cost ($/yr)

### Progress models

All metrics use log-linear trends (linear in log space) with analogue class `quantum_platform_progress`.

### TEA

Generalized cost is $ per target problem instance. It uses a simple scaling model:

- required code distance from p_phys
- logical cycle count from task definition
- wall-clock time from tau_phys_s and uptime
- annual cost amortized over throughput

### Maturity and requirements

Maturity requires the expected time per instance to be below a segment threshold.

Requirements inversion returns:

- maximum code distance
- maximum p_phys for a target instance cost
- minimum N_phys for the required distance

## 6.7 HTS magnets (`hts_magnet`)

### Minimum state vector

- `conductor_cost_per_kAm` — conductor cost ($/kA·m)
- `J_e_A_per_mm2` — engineering current density (A/mm^2)

### Progress models

- conductor cost: two-factor learning, analogue class `hts_conductor_cost`
- J_e: logistic saturation

### TEA

Generalized cost is $ per Tesla-meter, using a geometric factor inversely proportional to J_e.

### Maturity and requirements

Maturity requires:

- J_e above a minimum
- conductor cost below a maximum

Requirements inversion returns:

- maximum conductor cost for a target $/T·m
