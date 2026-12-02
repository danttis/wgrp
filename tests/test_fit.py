from types import SimpleNamespace

import numpy as np
import pytest

from wgrp.base_functions import Get, Parameters
from wgrp.compute import _validate_quantiles
from wgrp.model import wgrp_model
from wgrp import mle_wgrp
from wgrp.mle_wgrp import MleWgrp
from wgrp.r_functions import runif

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
