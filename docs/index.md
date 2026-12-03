<img src="assets/logo.png" alt="LOGO" width="300" style="display: block; margin: auto;" />

# MESOR WGRP - PACKAGE

The `wgrp` package is a data science tool aimed at analyzing widespread renewal processes. Using an approach based on WGRP (Weibull-based renewal processes) [[1]](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0133772), the package allows you to study the behavior of systems that suffer some type of interference after certain occurrences. Although generally used for physical systems, WGRP can be applied to any system with these characteristics.

### Application Examples

- **Equipment Breakdown**: After a few breaks, the system tends to weaken. It is possible to model and predict future breakdown behavior.
- **Decrease in a Company's Shares**: If a company presents significant drops, even at random intervals, these drops can explain its future behavior.

## How to use

A Jupyter notebook with usage examples of most functions is available on [GitHub](https://github.com/danttis/wgrp).

### Package Installation

To install the package, use the following command:

```bash
pip install wgrp
```

### Import and Use of the `wgrp_model` Class

The `wgrp_model` class has `fit` and `predict` functions, which are similar to those available in other machine learning packages for ease of use.

```python
from wgrp.model import wgrp_model
```

### Starting the Model with your Database

```python
# Initialize the model
model = wgrp_model()

# Example of failure data (time between failures - TBFs)
TBFs = [1, 2, 5]

# Fit the model to crash data
model.fit(TBFs) # See the function documentation for supported data types

# Make predictions
predict = model.predict(1)
```

---

### Forecasting Capabilities

- **Configurable prediction interval**: `predict` reports a 95% interval by
  default (quantiles 2.5% and 97.5%). Any other pair of probabilities can be
  set through the `quantiles` argument:

```python
# 90% prediction interval (Quantile_5 and Quantile_95 columns)
predictions = model.predict(3, quantiles=(0.05, 0.95))
```

- **Reproducible forecasts**: the sampling is seeded by `random_state`
  (default `0`), so the same fitted model and arguments always lead to the
  same forecasts. Pass `random_state=None` to let the sampling vary from
  call to call.

- **Conditional (state-based) forecasting**: the forecasts are conditioned
  on the state left by the last observed intervention -- the virtual age
  estimated by the fitted model. The point forecast (`best_prediction`) is
  a conditional expected trajectory: the theoretical conditional mean
  $E(X \mid \alpha, \beta, v)$ (Eq. 5 of Ferreira et al., 2015) chained on
  the fitted virtual ages, calibrated against the observed cumulative times
  via isotonic regression and, for the future interventions, anchored at the
  last observed cumulative time. `predict_conditional` exposes the same
  state-based scheme directly, returning the prediction interval, the
  simulated mean and median, and the theoretical conditional mean
  (`CondMean`):

```python
# State-based forecast of the next 4 interventions
forecast = model.predict_conditional(4)
```

References for the forecasting techniques: Ferreira, Firmino & Cristino (2015)
[theoretical conditional mean, Eq. 5; inverse transform sampling, Eq. 12];
Yañez, Joglar & Modarres (2002), *Reliability Engineering & System Safety*,
77(2), 167–180 [state-based GRP forecasting conditioned on the virtual
age]; Barlow et al. (1972), *Statistical Inference under Order
Restrictions*, Wiley [isotonic regression via pool-adjacent-violators].

A complete walkthrough of both schemes -- theory, construction, calibration
and references -- is available in the
[Conditional Forecasting and `best_prediction`](conditional_forecasting.md)
page.

---

### Additional Notes

- Be sure to consult the full documentation for additional details on the parameters and data types supported by the functions.
- For more examples and advanced usage, see the Jupyter notebook available in the GitHub repository.
