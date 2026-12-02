from types import SimpleNamespace

import numpy as np

from wgrp.base_functions import Get, Parameters
from wgrp.model import wgrp_model
from wgrp import mle_wgrp
from wgrp.mle_wgrp import MleWgrp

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
