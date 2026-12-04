# Conditional Forecasting and `best_prediction`

This page documents, in full detail, the forecasting machinery of the
`wgrp_model` class: the conditional (state-based) forecast exposed by
`predict_conditional`, and the conditional expected trajectory returned by
`predict` as the `best_prediction` column. Both schemes condition every
forecast on the *state* of the system at the end of the training data -- the
virtual age left by the last observed intervention -- instead of re-simulating
the whole history and cherry-picking the paths that best tracked it.

Throughout, $a$ (scale), $b$ (shape) and $q$ (rejuvenation) are the fitted WGRP
parameters, $v$ denotes the virtual age, and $X_i$ / $T_i$ denote the
interarrival time (TBE) and the cumulative time of the $i$-th intervention.

---

## Table of contents

1. [Background: the WGRP state (virtual age)](#background-the-wgrp-state-virtual-age)
2. [The conditional distribution of the next intervention](#the-conditional-distribution-of-the-next-intervention)
3. [`predict_conditional`: state-based forecasting](#predict_conditional-state-based-forecasting)
4. [`best_prediction`: the calibrated conditional trajectory](#best_prediction-the-calibrated-conditional-trajectory)
5. [The coherent fan chart of `predict`](#the-coherent-fan-chart-of-predict)
6. [How the two forecasts relate](#how-the-two-forecasts-relate)
7. [`predict` vs. `predict_conditional`](#predict-vs-predict_conditional)
8. [Reproducibility and prediction intervals](#reproducibility-and-prediction-intervals)
9. [Plotting](#plotting)
10. [Implementation notes](#implementation-notes)
11. [References](#references)

---

## Background: the WGRP state (virtual age)

After each intervention the system is left in some condition between
*as good as new* (AGAN) and *as bad as old* (ABAO). The WGRP formalism
summarizes this condition in a single number, the **virtual age** $v$, which
is updated at each intervention through the mixed Kijima virtual age function
(Ferreira et al., 2015):

$$
v_i = \pi \, \big(v_{i-1} + q\, x_i\big) + (1 - \pi)\, q \, \big(v_{i-1} + x_i\big),
$$

where $x_i$ is the time since the previous intervention, $q$ is the
rejuvenation parameter ($q = 0$ renews the system completely, $q = 1$ leaves
it as bad as old), and $\pi$ (the *propagation* coefficient) mixes the
Kijima Type I ($\pi = 1$) and Kijima Type II ($\pi = 0$) models. In the
intervention type-based formalism one $\pi$ is estimated per intervention
type (e.g. `Preventive` vs. `Corrective`).

After `fit`, the virtual ages of the observed history are available in
`model.optimum_['virtualAges']`. The last entry, `virtualAges[-1]`, is the
**state of the system**: the condition in which the last observed
intervention left it. Every forecast documented on this page conditions on
it.

## The conditional distribution of the next intervention

Given the state $v$, the time until the next intervention follows the
conditional WGRP distribution. Two objects derived from it drive the
forecasts:

- **The theoretical conditional mean** $E(X \mid a, b, v)$ (Eq. 5 of Ferreira
  et al., 2015). It is computed in closed form through the incomplete gamma
  function by `wgrp.moments._conditional_moments`, and chained over
  successive interventions by `_sample_conditional_moments`: each expected
  interarrival time is conditioned on the virtual age produced by the
  previous expected one.
- **The full conditional distribution**, sampled forward via the WGRP
  inverse transform (Eq. 12 of Ferreira et al., 2015) by
  `wgrp.compute._simulate_forward_times`: each of the `random_series`
  simulated paths starts from `previous_virtual_age`, draws the next TBEs
  through the quantile function `qwgrp`, and updates the virtual age with
  the given propagations.

This is the standard GRP forecasting scheme of the literature (Yañez et al.,
2002; Ferreira et al., 2015): *sample only the future, conditioned on the
current state*. It stands in contrast with the legacy unconditioned scheme,
which bootstraps the whole (past + future) history from scratch -- an
envelope whose future quantiles can even fall before the current system
time.

!!! note
    Only the mean is available in closed form at the moment:
    `_conditional_moments` returns `var = 0` as a placeholder. The
    dispersion of the forecast is obtained from the forward simulation, not
    from the theoretical variance.

## `predict_conditional`: state-based forecasting

`predict_conditional` exposes the state-based scheme directly. After
`model.fit(...)`:

```python
forecast = model.predict_conditional(4)
```

Parameters:

| Argument | Default | Description |
|---|---|---|
| `n_forecasts` | `1` | Number of future interventions to forecast. |
| `random_series` | `10000` | Number of forward-simulated paths. |
| `quantiles` | `(0.025, 0.975)` | Lower/upper probabilities of the prediction interval, in any order. |
| `random_state` | `0` | Seed of the forward simulation; `None` lets it vary. |

The returned `pandas.DataFrame` is indexed from the $(n+1)$-th intervention on
and contains:

- `Quantile_2.5` / `Quantile_97.5` (names follow the chosen `quantiles`):
  bounds of the prediction interval of the **cumulative** intervention
  times, from the percentiles of the forward simulation;
- `Mean` and `Median`: mean and median of the simulated cumulative paths;
- `CondMean`: the theoretical conditional mean (Eq. 5) chained on the
  expected interarrival times, anchored at the last observed cumulative
  time $T_n$.

For the future interventions the intervention *types* are unknown, so their
mixed Kijima propagation is fixed at the average of the coefficients fitted
on the observed interventions. For Kijima I and II this is exactly their
constant coefficient ($1$ and $0$); for the intervention type-based
formalism it is the average $\pi$ across the observed events.

The full result is also stored in `model.conditional_predictions`, a
dictionary with the keys `dataframe`, `optimum` (the selected model),
`parameters` (the ones used in the forward simulation),
`previousVirtualAge` (the conditioning state) and `quantile_names`.

## `best_prediction` (Provisional Result) : the calibrated conditional trajectory

The `predict` method keeps the familiar ML-style API but, since v0.2, its
point forecast -- the `best_prediction` column of the table in
`model.predictions['dataframe']` -- is a **conditional expected trajectory**:
the theoretical conditional mean chained on the fitted virtual ages,
calibrated against the observed cumulative times, and continued into the
future conditioned on the state of the system. It is built in five steps.

### Step 1 -- In-sample theoretical trajectory

For each observed intervention, the expected interarrival time is the
conditional mean (Eq. 5) evaluated at the virtual age left by the previous
intervention:

$$
\hat{T}_i \;=\; \sum_{j \le i} E\!\left(X_j \mid a, b, v_{j-1}\right),
\qquad v_0 = 0 .
$$

### Step 2 -- Isotonic calibration

Both trajectories are cumulative: the fitted one, $\hat{T}_i$ above, and the
observed one, $T_i = \sum_{j \le i} x_j$. The fitted values are then
**calibrated against the observations via least-squares isotonic regression**
(Pool-Adjacent-Violators; Barlow et al., 1972), as implemented in
`wgrp.compute._isotonic_regression_fit`: the calibrated in-sample
trajectory is the best non-decreasing approximation (in the least-squares
sense) of the observed cumulative times as a function of the fitted ones.
This removes the non-monotonic artifacts of the theoretical means while
keeping the model's level information.

### Step 3 -- Terminal drift

The **level bias** of the model expectations over the observed history is

$$
\delta \;=\; \text{calibrated}_n - \hat{T}_n,
$$

the gap between the calibrated and the raw fitted trajectories at the last
observed intervention. It is stored in the predictions dictionary as
`best_prediction_drift` and applied as a **drift correction** to the whole
future path (point forecast *and* predictive distribution), so that the
trajectory leaves the calibration anchored at the correct level.

### Step 4 -- State-based continuation

The future part is the standard conditional forecast: the expected
interarrival times $E(X \mid a, b, v_n)$ (Eq. 5, chained), conditioned on the
virtual age $v_n$ left by the last observed intervention, with the
propagation fixed at the observed average (as in `predict_conditional`),
anchored at the last observed cumulative time and corrected by the drift:

$$
\text{best prediction}_{n+k} \;=\; T_n + \delta + \sum_{j=1}^{k} E\!\left(X_{n+j} \mid a, b, v_{n+j-1}\right)
$$

The complete trajectory returned in the table is the concatenation of the
calibrated in-sample part (Steps 1--2) and the state-based future part
(Step 4). Unlike the legacy scheme, it already lives on the **absolute
observed time scale**, so it receives no offset from the table builder.

!!! note
    The legacy `best_prediction` -- the average of the `top_n_series`
    bootstrap paths that best tracked the observed series (RMSE-based
    cherry-picking) -- is kept only as an internal fallback. The
    `top_n_series` argument of `predict` is deprecated and has no effect.

## The coherent fan chart of `predict`

The same forward simulation that anchors the point forecast also drives the
**whole predictive distribution** of the future rows of the table
(`wgrp.model._pred`, `conditional_forecast`):

- the prediction interval bounds (`Quantile_2.5`/`Quantile_97.5` by
  default),
- the `Mean` column,
- the median path (`newQuantile` column, reported as
  `Best Quantile 0.5`).

Every future row therefore comes from **one single coherent distribution**.
The isotonic drift $\delta$ is a location correction applied to the entire
future fan, so `best_prediction` always sits inside its own prediction
interval; and the calibrated lower bound is floored at the current system
time $T_n$ -- the support of the next intervention time starts *now*.

Over the **observed history**, the table keeps the unconditioned bootstrap
envelope (bounds, `Mean` and in-sample median), which describes the
goodness-of-fit of the formalism rather than a forecast.

## How the two forecasts relate

`predict` and `predict_conditional` share the same state-based core, so
their outputs are exactly related: the future rows of `best_prediction`
equal the `CondMean` column of `predict_conditional` **plus** the isotonic
drift:

```python
import numpy as np

n = len(model.TBEs_)
m = 4

forecast = model.predict_conditional(m)
model.predict(m)

drift = model.predictions['best_prediction_drift']
bp = model.predictions['dataframe']['best_prediction'].values[n:n + m]

# identical (up to 2-decimal rounding)
np.column_stack([bp, forecast['CondMean'].values + drift])
```

Use `predict_conditional` when the interest is the *raw* conditional
forecast -- the uncalibrated conditional mean, median and interval, in a
single, self-contained table. Use `predict` when a calibrated trajectory
over the whole (observed + future) horizon is wanted, together with the
coherent fan chart and the plotting machinery.

## `predict` vs. `predict_conditional`

| | `predict` | `predict_conditional` |
|---|---|---|
| Point forecast | `best_prediction`: calibrated conditional trajectory (in-sample + future) | `CondMean` (theoretical), plus simulated `Mean` and `Median` |
| In-sample rows | Unconditioned bootstrap envelope + calibrated trajectory | -- (future rows only) |
| Future rows | Conditional predictive distribution + drift | Conditional predictive distribution |
| Calibration | Isotonic regression (PAVA) + terminal drift | None |
| Interval/`Mean`/median | Future rows coherent with `best_prediction` | All rows from the forward simulation |
| Returned object | `best_prediction` array (from the $n$-th intervention on); full table in `model.predictions` | DataFrame from the $(n+1)$-th intervention on |
| Extra arguments | `n_steps_ahead`, `top_n_series` (deprecated) | -- |

## Reproducibility and prediction intervals

Both methods validate their `quantiles` pair up front (`_validate_quantiles`:
exactly two distinct probabilities strictly inside $(0, 1)$, in any order)
and seed their sampling with `random_state` (default `0`): the same fitted
model, arguments and seed always reproduce the same forecasts, while
`random_state = None` lets the sampling vary from call to call. The interval
columns are named after the chosen probabilities -- e.g.
`quantiles=(0.05, 0.95)` produces the 90% interval in the columns
`Quantile_5` and `Quantile_95`.

## Plotting

`model.plot()` visualizes the common (legacy) bootstrap scheme only -- no
`best_prediction`, no `best_quantile`/`newQuantile` and no conditional
predictive distribution. The gray paths are unconditioned bootstrap series
drawn over their whole simulated range (observed history plus the future
interventions of the last `predict` call), each one following its own natural
flow; the black bounds and the red mean are the quantiles and the mean of that
same bootstrap distribution, on the same scale as the gray paths. The plot
also displays the observed series (blue) and the end of the training data
(marked by a vertical dashed green line). The conditional predictive
distribution itself is reported in the tables returned by `predict` and
`predict_conditional`.

## Implementation notes

| Piece | Location |
|---|---|
| Theoretical conditional mean (Eq. 5), chained | `wgrp/moments.py` (`_conditional_moments`, `_sample_conditional_moments`) |
| Forward simulation (Eq. 12) | `wgrp/compute.py` (`_simulate_forward_times`, via `qwgrp`) |
| Isotonic regression (PAVA) | `wgrp/compute.py` (`_isotonic_regression_fit`) |
| Quantile validation | `wgrp/compute.py` (`_validate_quantiles`) |
| `best_prediction` + fan chart assembly | `wgrp/model.py` (`_pred`), `wgrp/compute.py` (`_cumulative_forecast_times`, `_compute_forecasting_table`) |
| `predict_conditional` | `wgrp/model.py` (`_conditional_pred`) |
| Mixed Kijima virtual age | `wgrp/virtual_ages.py` (`virtual_age`, `get_sample_virtual_ages`) |

## References

1. Ferreira RJ, Firmino PRA, Cristino CT (2015). *A Mixed Kijima Model Using
   the Weibull-Based Generalized Renewal Processes*. PLoS ONE, 10(7),
   e0133772. https://doi.org/10.1371/journal.pone.0133772
   (mixed Kijima virtual age; theoretical conditional mean, Eq. 5; inverse
   transform sampling, Eq. 12).
2. Yañez M, Joglar F, Modarres M (2002). *Generalized renewal process for
   analysis of repairable systems with limited failure experience*.
   Reliability Engineering & System Safety, 77(2), 167–180.
   https://doi.org/10.1016/S0951-8320(02)00044-3
   (state-based GRP forecasting conditioned on the virtual age).
3. Barlow RE, Bartholomew DJ, Bremner JM, Brunk HD (1972). *Statistical
   Inference under Order Restrictions*. Wiley, New York.
   (isotonic regression via pool-adjacent-violators, used in the
   calibration).
4. Robertson T, Wright FT, Dykstra RL (1988). *Order-Restricted
   Statistical Inference*. Wiley, New York.
   (isotonic regression, further reading).
5. Kijima M (1989). *Some results for repairable systems with general
   repair*. Journal of Applied Probability, 26(1), 193–204.
   https://doi.org/10.2307/3214319
   (Kijima Type I and Type II virtual age models).
