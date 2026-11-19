import numpy as np
import pandas as pd
import pytest

from scamwarn import sdt, experiment as ex, microsim as ms


def test_sdt_roundtrip():
    d, c = 1.7, 0.3
    dh, ch = sdt.rates_to_sdt(sdt.miss(c, d), sdt.act_legit(c, d))
    assert abs(dh - d) < 1e-9 and abs(ch - c) < 1e-9


def test_worked_example():
    d, c = sdt.rates_to_sdt(0.30, 0.90)
    d2, c2 = sdt.rates_to_sdt(0.20, 0.75)
    assert d2 < d and c2 > c


@pytest.mark.parametrize("seed", range(5))
def test_prop1_sign(seed):
    rng = np.random.default_rng(seed)
    for _ in range(500):
        d, pi = rng.uniform(0.3, 4), rng.uniform(0.01, 0.5)
        L, B, c = rng.uniform(1, 1e4), rng.uniform(1, 1e3), rng.uniform(-3, 3)
        cs = sdt.c_star(d, pi, L, B)
        if abs(c - cs) > 1e-6:
            assert np.sign(sdt.dU_dc(c, d, pi, L, B)) == np.sign(cs - c)


def test_prop2_positive():
    rng = np.random.default_rng(1)
    for _ in range(1000):
        assert sdt.dU_dd(rng.uniform(-3, 3), rng.uniform(0.2, 4), rng.uniform(0.01, 0.5),
                         rng.uniform(1, 1e4), rng.uniform(1, 1e3)) > 0


def test_prop5_monotone():
    t = np.linspace(0, 40, 200)
    assert np.all(np.diff(sdt.warning_value(t, 0.001, 0.02, 0.15, 0.4, 8)) < 0)


def test_calibration_matches_targets():
    pop = ms.calibrate(ms.thai_population(20_000, np.random.default_rng(0)), "S3")
    t = ms.au_targets()
    got = pop.groupby("age_group", observed=True).m.mean().reindex(t.index)
    assert np.allclose(got.values, t.m.values, atol=1e-6)
    inc = (52 * pop.lam * pop.m * ms.CENTRAL["q"]).mean()
    assert abs(inc - ms.CENTRAL["incidence"]) < 1e-9


def test_scenarios_observationally_equivalent():
    pop0 = ms.thai_population(20_000, np.random.default_rng(0))
    a = ms.calibrate(pop0, "S1").groupby("age_group", observed=True).m.mean()
    b = ms.calibrate(pop0, "S2").groupby("age_group", observed=True).m.mean()
    assert np.allclose(a.values, b.values, atol=1e-6)


def test_randomisation_balanced_within_strata():
    s, _ = ex.simulate_experiment(2000, seed=3)
    counts = s.groupby(["stratum", "arm"]).size().unstack().fillna(0)
    assert (counts.max(axis=1) - counts.min(axis=1)).max() <= 1


def test_probit_recovers_effects():
    s, resp = ex.simulate_experiment(4000, seed=11)
    p = ex.sdt_probit(s, resp)
    assert abs(p["dc_V"][0] - s.tau_c_true.mean()) < 0.08
    assert abs(p["dd_T"][0] - s.tau_d_true.mean()) < 0.12
    assert abs(p["dd_V"][0]) < 3 * p["dd_V"][1] + 0.02
