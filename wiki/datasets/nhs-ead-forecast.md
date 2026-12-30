---
type: Dataset
title: NHS-EAD Forecast
description: Bristol NHS daily Estimated Avoidable Deaths from ED admission delays and 220+ high-frequency hospital operational predictors (2023–2026).
resource: https://github.com/SPHERE-PPL/NHS-EAD-forecast
tags: [dataset, nhs, avoidable-deaths, healthcare-forecasting, sphere-ppl]
status: stable
generated: { by: antigravity/gemini-neon, at: "2026-12-30T04:12:00Z" }
sources:
  - id: nhs-repo
    resource: https://github.com/SPHERE-PPL/NHS-EAD-forecast
    title: SPHERE-PPL/NHS-EAD-forecast
    author: "team:sphere-ppl"
    last_modified: "2026-06-18T00:00:00Z"
---

# Overview

The SPHERE-PPL NHS Severe Patient Harm Forecasting Contest targets daily **Estimated Avoidable Deaths (`estimated_avoidable_deaths`)** arising from Emergency Department (ED) admission delays across the Bristol NHS healthcare system.[^nhs-repo]

# Schema

Local files downloaded under `data/nhs-ead/`:

| File | Coverage | Format | Notes |
|---|---|---|---|
| `turingAI_forecasting_challenge_dataset.csv` | Development: `2023-03-16` to `2025-09-30` (~929 days; dummy `-9999` thereafter) | Long CSV (~1.7 GB) | `dt`, `metric_name`, `coverage`, `value`, `coverage_label`, `variable_type` |
| `turingAI_forecasting_challenge_validation_dataset.csv` | Assessment: `2025-10-01` to `2026-02-17` (140 days) | Long CSV (~217 MB) | Same columns; ISO-8601 UTC timestamps (`...Z`) |
| `metric_metadata.csv` | 348 `(metric_name, coverage_label)` definitions | CSV | Recording frequencies from 15 min to daily across BRI, NBT, Weston, SWAST, etc. |

# Official Forecasting Rules and Metrics

- **Midday cutoff:** Forecasts for days $D+1$ to $D+10$ may use only covariate records up to `12:00:00` UTC on day $D$.[^nhs-repo]
- **Three-day target reporting lag ($\delta_Y = 3$):** On forecast day $D$, historical values of `estimated_avoidable_deaths` are available only up to and including day $D-3$.[^nhs-repo]
- **Evaluation windows:** 131 sliding 10-day windows across the 140-day assessment period (`2025-10-01` through `2026-02-17`).[^nhs-repo]
- **Primary scores:**
  $$\mathrm{MSE}_{1\text{--}5\mathrm{d}} = \frac{1}{131 \times 5} \sum_{p=1}^{131}\sum_{d=1}^{5} (Y_{p,d} - \hat{Y}_{p,d})^2, \qquad \mathrm{MSE}_{6\text{--}10\mathrm{d}} = \frac{1}{131 \times 5} \sum_{p=1}^{131}\sum_{d=6}^{10} (Y_{p,d} - \hat{Y}_{p,d})^2$$

[^nhs-repo]: SPHERE-PPL/NHS-EAD-forecast repository README and example report.
