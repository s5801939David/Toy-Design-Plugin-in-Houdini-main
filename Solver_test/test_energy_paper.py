import numpy as np
import pytest

from conftest import ABS_TOL
from inflatable import energy


def test_standard_neo_hookean_matches_eq3_stretch_form():
    l1 = 1.35
    l2 = 0.82
    mu = 2.5

    psi, d1, d2 = energy.standard_neo_hookean(l1, l2, mu=mu)

    expected_psi = 0.5 * mu * (l1 * l1 + l2 * l2 + 1.0 / (l1 * l1 * l2 * l2) - 3.0)
    expected_d1 = mu * (l1 - l1 ** -3.0 * l2 ** -2.0)
    expected_d2 = mu * (l2 - l1 ** -2.0 * l2 ** -3.0)
    assert psi == pytest.approx(expected_psi, abs=ABS_TOL)
    assert d1 == pytest.approx(expected_d1, abs=ABS_TOL)
    assert d2 == pytest.approx(expected_d2, abs=ABS_TOL)


def test_lam2_star_matches_eq5_minimizer():
    assert energy.lam2_star(4.0) == pytest.approx(0.5)
    assert energy.lam2_star(np.array([1.0, 4.0, 9.0])).tolist() == pytest.approx(
        [1.0, 0.5, 1.0 / 3.0]
    )


def test_relaxed_energy_slack_regime_has_zero_energy_and_stress():
    psi, d1, d2 = energy.relaxed_energy(0.8, 0.7)

    assert psi == pytest.approx(0.0, abs=ABS_TOL)
    assert d1 == pytest.approx(0.0, abs=ABS_TOL)
    assert d2 == pytest.approx(0.0, abs=ABS_TOL)


def test_relaxed_energy_wrinkled_regime_has_no_transverse_stress():
    l1 = 1.44
    l2 = 0.4
    l2_star = energy.lam2_star(l1)

    psi, d1, d2 = energy.relaxed_energy(l1, l2)
    expected_psi, expected_d1, _ = energy.standard_neo_hookean(l1, l2_star)

    assert psi == pytest.approx(expected_psi, rel=1e-10)
    assert d1 == pytest.approx(expected_d1, rel=1e-10)
    assert d2 == pytest.approx(0.0, abs=ABS_TOL)


def test_relaxed_energy_taut_regime_matches_unrelaxed_model():
    l1 = 1.2
    l2 = 1.1

    assert energy.relaxed_energy(l1, l2) == pytest.approx(
        energy.standard_neo_hookean(l1, l2),
        rel=1e-12,
        abs=1e-12,
    )


def test_relaxed_energy_is_vectorized_and_finite():
    l1 = np.array([0.8, 1.1, 1.4, 2.0])
    l2 = np.array([0.7, 0.6, 1.0, 1.5])

    psi, d1, d2 = energy.relaxed_energy(l1, l2)

    assert psi.shape == l1.shape
    assert d1.shape == l1.shape
    assert d2.shape == l1.shape
    assert np.isfinite(psi).all()
    assert np.isfinite(d1).all()
    assert np.isfinite(d2).all()
