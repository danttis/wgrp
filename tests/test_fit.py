import pytest
from types import SimpleNamespace

import numpy as np

from wgrp.base_functions import Get, Parameters
from wgrp.model import wgrp_model
from wgrp import mle_wgrp
from wgrp.mle_wgrp import MleWgrp
from wgrp.wgrp_functions import ic_wgrp

random_values = [10, 12, 15, 4, 56, 12, 22, 13]


def test_fit():
    model = wgrp_model()
    model.fit(random_values)

    assert model


def test_predict():
    model = wgrp_model()
    model.fit(random_values)
    pred = model.predict(3)

    assert len(pred) > 0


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
