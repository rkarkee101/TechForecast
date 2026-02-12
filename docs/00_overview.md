# Overview

## Goal

The toolkit is built to support testable, decision-oriented technology forecasts:

- When does a new technology become economically competitive in a well-defined segment?
- What is the probability it reaches competitiveness within a given horizon?
- Which uncertainties drive the answer and therefore which data is worth collecting?

## Pipeline

The workflow is split into three explicit stages:

1. **prerun**: read basic input data (historical trajectories) and fit progress models.
2. **run**: Monte Carlo simulate progress + economics + adoption from the fitted models.
3. **postrun**: create reports, plots and sensitivity summaries.

See the other docs in this folder for the full mathematical description.
