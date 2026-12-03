from types import SimpleNamespace

import numpy as np
import pytest

from wgrp.base_functions import Get, Parameters
from wgrp.compute import _validate_quantiles, _simulate_forward_times, _isotonic_regression_fit
from wgrp.model import wgrp_model
from wgrp import mle_wgrp
from wgrp.mle_wgrp import MleWgrp
from wgrp.r_functions import runif
from wgrp.wgrp_functions import ic_wgrp

random_values = [10, 12, 15, 4, 56, 12, 22, 13]

fast_fit = {
    "swarmsize": 50,
    "maxiter": 30,
    "seed": 1,
}


def test_fit():
    model = wgrp_model()
    model.fit(random_values)

    assert model


def test_predict():
    model = wgrp_model()
    model.fit(random_values)
    pred = model.predict(3)

    assert len(pred) > 0


def test_validate_quantiles():
    # order-independent: any permutation of the pair is accepted
    assert _validate_quantiles((0.025, 0.975)) == (0.025, 0.975)
    assert _validate_quantiles((0.975, 0.025)) == (0.025, 0.975)
    assert _validate_quantiles([0.05, 0.95]) == (0.05, 0.95)

    for bad in [(0.5,), (0.05, 0.95, 0.99), (0.1, 0.1), (0.0, 0.9), (0.1, 1.0), 0.5]:
        with pytest.raises(ValueError):
            _validate_quantiles(bad)


def test_predict_default_quantiles():
    model = wgrp_model()
    model.fit(random_values, optimizer_options=fast_fit)
    model.predict(2, random_series=200)

    df = model.predictions["dataframe"]
    assert "Quantile_2.5" in df.columns and "Quantile_97.5" in df.columns
    assert model.predictions["quantile_names"] == {
        "lower": "Quantile_2.5",
        "upper": "Quantile_97.5",
    }


def test_predict_custom_quantiles():
    model = wgrp_model()
    model.fit(random_values, optimizer_options=fast_fit)

    model.predict(2, random_series=200, quantiles=(0.05, 0.95))
    df = model.predictions["dataframe"].copy()
    assert "Quantile_5" in df.columns and "Quantile_95" in df.columns
    assert model.predictions["quantile_names"] == {
        "lower": "Quantile_5",
        "upper": "Quantile_95",
    }

    # the narrower 90% interval must lie inside the default 95% one
    model.predict(2, random_series=200)
    df_95 = model.predictions["dataframe"]
    assert (df_95["Quantile_2.5"] <= df["Quantile_5"]).all()
    assert (df_95["Quantile_97.5"] >= df["Quantile_95"]).all()


def test_runif_uses_numpy_global_generator():
    # the sampling must be reproducible via numpy seeding: the library
    # itself no longer seeds anything internally
    np.random.seed(42)
    draws_a = runif(5)
    np.random.seed(42)
    draws_b = runif(5)
    assert draws_a == draws_b

    np.random.seed(42)
    draws_c = runif(5)
    assert draws_a == draws_c


def test_predict_reproducible_with_same_random_state():
    model = wgrp_model()
    model.fit(random_values, optimizer_options=fast_fit)

    model.predict(2, random_series=200, random_state=7)
    df_a = model.predictions["dataframe"].copy()
    model.predict(2, random_series=200, random_state=7)
    df_b = model.predictions["dataframe"]

    cols = ["Quantile_2.5", "Mean", "Quantile_97.5"]
    assert (df_a[cols].values == df_b[cols].values).all()


def test_predict_varies_with_different_random_state():
    model = wgrp_model()
    model.fit(random_values, optimizer_options=fast_fit)

    model.predict(2, random_series=200, random_state=1)
    df_a = model.predictions["dataframe"]
    model.predict(2, random_series=200, random_state=2)
    df_b = model.predictions["dataframe"]

    assert (df_a["Quantile_97.5"].values != df_b["Quantile_97.5"].values).any()


def test_simulate_forward_times_conditions_on_virtual_age():
    # the median of the first interarrival time must match the WGRP inverse
    # transform (Eq. 12 of Ferreira et al., 2015) with u = 0.5:
    # x = a * ((v/a)^b - ln u)^(1/b) - v
    a, b, q, v = 10.0, 2.0, 0.5, 5.0
    tbes = _simulate_forward_times(a, b, q, [1.0], v, 1, 3000, random_state=3)

    theoretical_median = a * ((v / a) ** b - np.log(0.5)) ** (1 / b) - v
    assert np.isclose(np.median(tbes[:, 0]), theoretical_median, rtol=0.05)

    # the second step must start from the virtual age left by the first one
    tbes2 = _simulate_forward_times(a, b, q, [1.0, 1.0], v, 2, 3000, random_state=3)
    assert tbes2.shape == (3000, 2)
    assert (tbes2[:, 0] >= 0).all()


def test_predict_conditional():
    model = wgrp_model()
    model.fit(random_values, optimizer_options=fast_fit)
    df = model.predict_conditional(2, random_series=300, random_state=5)

    n = len(random_values)
    assert list(df["Intervention"]) == [n + 1, n + 2]
    assert "Quantile_2.5" in df.columns and "Quantile_97.5" in df.columns
    # the simulated mean/median lie inside the prediction interval
    assert (df["Quantile_2.5"] <= df["Mean"]).all()
    assert (df["Mean"] <= df["Quantile_97.5"]).all()
    assert (df["Quantile_2.5"] <= df["Median"]).all()
    assert (df["Median"] <= df["Quantile_97.5"]).all()
    # cumulative intervention times grow monotonically and start after the
    # last observed one
    assert (df["Quantile_2.5"] >= sum(random_values)).all()
    assert df["Mean"].iloc[1] > df["Mean"].iloc[0]

    # reproducible under the same random_state
    df2 = model.predict_conditional(2, random_series=300, random_state=5)
    assert (df2.values == df.values).all()


def test_predict_conditional_custom_quantiles():
    model = wgrp_model()
    model.fit(random_values, optimizer_options=fast_fit)
    df = model.predict_conditional(
        2, random_series=300, quantiles=(0.05, 0.95), random_state=5
    )

    assert "Quantile_5" in df.columns and "Quantile_95" in df.columns


def test_isotonic_regression_fit_pools_violations():
    # already monotone: the fit is the identity
    fitted = _isotonic_regression_fit([1, 2, 3], [1.0, 2.0, 3.0])
    assert np.allclose(fitted, [1.0, 2.0, 3.0])

    # a decreasing pair is pooled into its least-squares monotone mean
    fitted = _isotonic_regression_fit([1, 2, 3], [3.0, 1.0, 2.0])
    assert np.allclose(fitted, [2.0, 2.0, 2.0])

    # unsorted regressor: fitted values must come back in the input order
    # and be non-decreasing in x (x=1 -> 0, x=2 -> 1, x=3 -> 2)
    fitted = _isotonic_regression_fit([3, 1, 2], [2.0, 0.0, 1.0])
    assert np.allclose(fitted, [2.0, 0.0, 1.0])


def test_predict_best_prediction_is_conditional_trajectory():
    model = wgrp_model()
    model.fit(random_values, optimizer_options=fast_fit)
    n = len(random_values)
    model.predict(3, random_series=200, random_state=1)

    df = model.predictions["dataframe"]
    bp = df["best_prediction"].values

    # full trajectory over the n observed + m forecast interventions
    assert len(bp) == n + 3
    # cumulative intervention times are strictly increasing
    assert (np.diff(bp) > 0).all()
    # it lives on the absolute observed scale: the in-sample part must be
    # comparable to the observed cumulative times (no artificial offset)
    observed = np.cumsum(random_values)
    assert np.allclose(bp[:n], observed, rtol=0.5)
    # and the future part continues from the last observed cumulative time
    assert bp[n - 1] >= observed[-1] - 1e-6
    assert (bp[n:] > observed[-1]).all()

    # the future part must equal the conditional forecast (CondMean of
    # predict_conditional) plus the isotonic drift correction
    drift = model.predictions["best_prediction_drift"]
    cond = model.predict_conditional(3, random_series=200, random_state=1)
    assert np.allclose(bp[n:], cond["CondMean"].values + drift, atol=0.05)


def test_predict_future_rows_are_coherent():
    """Every future row of the forecast table comes from one conditional
    distribution: the interval, the Mean, the median and the point forecast
    must be mutually coherent and physically possible."""
    model = wgrp_model()
    model.fit(random_values, optimizer_options=fast_fit)
    n = len(random_values)
    observed_total = sum(random_values)
    model.predict(3, random_series=500, random_state=2)

    df = model.predictions["dataframe"]
    bp = df["best_prediction"].values[n:]
    lower = df["Quantile_2.5"].values[n:]
    mean = df["Mean"].values[n:]
    median = df["newQuantile"].values[n:]
    upper = df["Quantile_97.5"].values[n:]

    # physically possible: a future intervention cannot be scheduled
    # before the current system time
    assert (lower >= observed_total - 1e-6).all()

    # mutually coherent: ordered and all from the same distribution
    assert (lower <= median).all()
    assert (median <= upper).all()
    assert (lower <= mean).all()
    assert (mean <= upper).all()
    assert (lower <= bp).all()
    assert (bp <= upper).all()

    # the conditional band must match predict_conditional's own band,
    # shifted by the isotonic drift (the table shows the calibrated
    # predictive distribution) and truncated at the current system time
    # (a future intervention cannot be scheduled in the past)
    drift = model.predictions["best_prediction_drift"]
    cond = model.predict_conditional(3, random_series=500, random_state=2)
    expected_lower = np.maximum(
        cond["Quantile_2.5"].values + drift, observed_total
    )
    assert np.allclose(lower, expected_lower, atol=0.05)
    assert np.allclose(upper, cond["Quantile_97.5"].values + drift, atol=0.05)

    # the median path replaces the legacy in-sample quantile search
    assert model.predictions["best_quantile"] == 0.5


def test_predict_invalid_quantiles_raise_before_computing():
    model = wgrp_model()
    model.fit(random_values, optimizer_options=fast_fit)

    with pytest.raises(ValueError):
        model.predict(1, quantiles=(0.05,))


def test_particle_swarm_optimizer_options(monkeypatch):
    captured = {}

    def fake_pso(func, lower, upper, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(x=np.array([1.5]), fun=2.0)

    monkeypatch.setattr(mle_wgrp, "pso", fake_pso)
    monkeypatch.setattr(
        mle_wgrp,
        "_get_virtual_ages_and_a",
        lambda *args: {"a": 1.0, "virtualAges": np.array([1.0])},
    )

    formalism = Parameters().FORMALISM
    p_parameters = Get().get_parameters(
        b=1,
        formalism=formalism["RP"],
    )
    mle = MleWgrp(
        [1.0, 2.0],
        p_parameters,
        random_state=3,
        optimizer="ps",
        optimizer_options={
            "swarmsize": 25,
            "maxiter": 50,
            "seed": 42,
        },
    )

    result = mle.minimization()

    assert result["b"] == 1.5
    assert captured["swarmsize"] == 25
    assert captured["maxiter"] == 50
    assert captured["seed"] == 42


def test_simulated_annealing_optimizer_options(monkeypatch):
    captured = {}

    def fake_dual_annealing(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(x=np.array([1.25]), fun=3.0)

    monkeypatch.setattr(
        mle_wgrp.optimize,
        "dual_annealing",
        fake_dual_annealing,
    )
    monkeypatch.setattr(
        mle_wgrp,
        "_get_virtual_ages_and_a",
        lambda *args: {"a": 1.0, "virtualAges": np.array([1.0])},
    )

    formalism = Parameters().FORMALISM
    p_parameters = Get().get_parameters(
        b=1,
        formalism=formalism["RP"],
    )
    mle = MleWgrp(
        [1.0, 2.0],
        p_parameters,
        random_state=3,
        optimizer="sa",
        optimizer_options={
            "maxiter": 12,
            "initial_temp": 20,
            "seed": 42,
        },
    )

    result = mle.minimization()

    assert result["b"] == 1.25
    assert captured["maxiter"] == 12
    assert captured["initial_temp"] == 20
    assert captured["seed"] == 42


def test_intervention_type_model_is_mixed_kijima():
    """
    Mixed Kijima model (Ferreira et al., 2015, Eq. 1): one propagation
    coefficient (theta) per intervention type, with theta = 1 leading to
    Kijima Type I and theta = 0 leading to Kijima Type II.
    """
    formalism = Parameters().FORMALISM
    x = [5.0, 3.0, 4.0, 6.0, 2.0, 7.0, 3.0, 5.0]
    types = ["Corrective", "Preventive"] * 4

    p_mk = Get().get_parameters(
        b=1,
        q=0.5,
        interventionsTypes=types,
        formalism=formalism["INTERVENTION_TYPE"],
    )
    p_k2 = Get().get_parameters(b=1, q=0.5, formalism=formalism["KIJIMA_II"])
    mle_mk = MleWgrp(x, p_mk, random_state=0)
    mle_k2 = MleWgrp(x, p_k2, random_state=0)

    # theta = 0 for every type reproduces exactly Kijima II (nested model)
    b, q = 1.3, 0.4
    f_mk = mle_mk.objective_function([b, q, 0.0, 0.0])
    f_k2 = mle_k2.objective_function([b, q])
    assert np.isclose(f_mk, f_k2)

    # distinct per-type thetas really change the likelihood
    f_mix = mle_mk.objective_function([b, q, 1.0, 0.0])
    assert not np.isclose(f_mk, f_mix)


def test_intervention_type_fit_returns_thetas():
    formalism = Parameters().FORMALISM
    x = [5.0, 3.0, 4.0, 6.0, 2.0, 7.0]
    types = ["Corrective", "Preventive"] * 3

    p = Get().get_parameters(
        b=1,
        q=0.5,
        interventionsTypes=types,
        formalism=formalism["INTERVENTION_TYPE"],
    )
    result = MleWgrp(
        x,
        p,
        random_state=0,
        optimizer_options={"swarmsize": 30, "maxiter": 20, "seed": 1},
    ).minimization()

    # one theta per intervention type present in the data
    assert set(result["thetas"]) == {"Corrective", "Preventive"}
    assert all(0 <= t <= 1 for t in result["thetas"].values())

    # the fitted propagations follow the type of each intervention
    for event_type, propagation in zip(types, result["propagations"]):
        assert np.isclose(propagation, result["thetas"][event_type])


def test_intervention_type_single_type_fits_one_theta():
    formalism = Parameters().FORMALISM
    x = [5.0, 3.0, 4.0, 6.0, 2.0, 7.0]

    # a single string means all interventions share the same type
    p = Get().get_parameters(
        b=1,
        q=0.5,
        interventionsTypes="Preventive",
        formalism=formalism["INTERVENTION_TYPE"],
    )
    result = MleWgrp(
        x,
        p,
        random_state=0,
        optimizer_options={"swarmsize": 30, "maxiter": 20, "seed": 1},
    ).minimization()

    assert set(result["thetas"]) == {"Preventive"}
    assert len(result["optimum"]) == 3  # [b, q, theta]


def test_intervention_type_wrong_length_raises():
    formalism = Parameters().FORMALISM
    p = Get().get_parameters(
        b=1,
        q=0.5,
        interventionsTypes=["Corrective", "Preventive"],
        formalism=formalism["INTERVENTION_TYPE"],
    )

    with pytest.raises(ValueError):
        MleWgrp([1.0, 2.0, 3.0, 4.0], p, random_state=0)


def test_ic_wgrp_intervention_type_counts_fitted_thetas():
    formalism = Parameters().FORMALISM
    x = [1.0] * 10

    # two intervention types present in the data: 5 parameters (a, b, q, 2x theta)
    mk_obj = {
        "parameters": {
            "formalism": formalism["INTERVENTION_TYPE"],
            "interventionsTypes": ["Corrective", "Preventive"] * 5,
        },
        "thetas": {"Corrective": 0.2, "Preventive": 0.7},
        "optimum_value": -10.0,
    }
    ic = ic_wgrp(mk_obj, x)
    assert np.isclose(ic["BIC"], 20.0 + 5 * np.log(10))

    # a single intervention type: 4 parameters (a, b, q, 1x theta)
    cm_obj = {
        "parameters": {
            "formalism": formalism["INTERVENTION_TYPE"],
            "interventionsTypes": ["Corrective"] * 10,
        },
        "thetas": {"Corrective": 0.3},
        "optimum_value": -10.0,
    }
    ic = ic_wgrp(cm_obj, x)
    assert np.isclose(ic["BIC"], 20.0 + 4 * np.log(10))
