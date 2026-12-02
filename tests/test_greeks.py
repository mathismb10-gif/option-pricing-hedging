import numpy as np
import pytest

from src.black_scholes import bs_call, bs_put
from src.greeks import delta_call, delta_put, gamma, vega, theta_call, theta_put

S0, K, r, sigma, T = 100.0, 100.0, 0.04, 0.2, 1.0
ARGS = (S0, K, r, sigma, T)

SPOTS = np.linspace(50, 150, 41)


# --- reference values (d1 = 0.3, d2 = 0.1) ---

def test_reference_values():
    assert delta_call(*ARGS) == pytest.approx(0.6179, abs=1e-4)
    assert delta_put(*ARGS) == pytest.approx(-0.3821, abs=1e-4)
    assert gamma(*ARGS) == pytest.approx(0.019069, abs=1e-6)
    assert vega(*ARGS) == pytest.approx(38.139, abs=1e-3)
    assert theta_call(*ARGS) == pytest.approx(-5.8885, abs=1e-4)
    assert theta_put(*ARGS) == pytest.approx(-2.0453, abs=1e-4)


# --- analytic Greeks vs finite differences on the pricer ---

@pytest.mark.parametrize("spot", [70.0, 100.0, 130.0])
def test_delta_matches_central_difference(spot):
    h = 1e-3
    fd_call = (bs_call(spot + h, K, r, sigma, T) - bs_call(spot - h, K, r, sigma, T)) / (2 * h)
    fd_put = (bs_put(spot + h, K, r, sigma, T) - bs_put(spot - h, K, r, sigma, T)) / (2 * h)
    assert delta_call(spot, K, r, sigma, T) == pytest.approx(fd_call, abs=1e-6)
    assert delta_put(spot, K, r, sigma, T) == pytest.approx(fd_put, abs=1e-6)


@pytest.mark.parametrize("spot", [70.0, 100.0, 130.0])
def test_gamma_matches_second_difference(spot):
    h = 1e-2
    fd = (bs_call(spot + h, K, r, sigma, T) - 2 * bs_call(spot, K, r, sigma, T)
          + bs_call(spot - h, K, r, sigma, T)) / h**2
    assert gamma(spot, K, r, sigma, T) == pytest.approx(fd, abs=1e-5)


@pytest.mark.parametrize("spot", [70.0, 100.0, 130.0])
def test_vega_matches_central_difference(spot):
    h = 1e-4
    fd = (bs_call(spot, K, r, sigma + h, T) - bs_call(spot, K, r, sigma - h, T)) / (2 * h)
    assert vega(spot, K, r, sigma, T) == pytest.approx(fd, rel=1e-6)


@pytest.mark.parametrize("spot", [70.0, 100.0, 130.0])
def test_theta_matches_central_difference(spot):
    # theta = dC/dt = -dC/dT (time passing shortens the maturity)
    h = 1e-4
    fd_call = -(bs_call(spot, K, r, sigma, T + h) - bs_call(spot, K, r, sigma, T - h)) / (2 * h)
    fd_put = -(bs_put(spot, K, r, sigma, T + h) - bs_put(spot, K, r, sigma, T - h)) / (2 * h)
    assert theta_call(spot, K, r, sigma, T) == pytest.approx(fd_call, abs=1e-5)
    assert theta_put(spot, K, r, sigma, T) == pytest.approx(fd_put, abs=1e-5)


# --- relations coming from put-call parity ---

def test_delta_call_minus_delta_put_is_one():
    assert np.allclose(delta_call(SPOTS, K, r, sigma, T) - delta_put(SPOTS, K, r, sigma, T), 1.0)


def test_theta_call_minus_theta_put():
    # d/dt of C - P = S - K e^{-r(T-t)}  ->  theta_C - theta_P = -r K e^{-rT}
    diff = theta_call(SPOTS, K, r, sigma, T) - theta_put(SPOTS, K, r, sigma, T)
    assert np.allclose(diff, -r * K * np.exp(-r * T))


# --- signs and ranges ---

def test_delta_ranges():
    assert np.all((delta_call(SPOTS, K, r, sigma, T) > 0) & (delta_call(SPOTS, K, r, sigma, T) < 1))
    assert np.all((delta_put(SPOTS, K, r, sigma, T) > -1) & (delta_put(SPOTS, K, r, sigma, T) < 0))


def test_delta_call_increases_with_spot():
    # dDelta/dS = gamma > 0
    assert np.all(np.diff(delta_call(SPOTS, K, r, sigma, T)) > 0)


def test_gamma_and_vega_positive():
    assert np.all(gamma(SPOTS, K, r, sigma, T) > 0)
    assert np.all(vega(SPOTS, K, r, sigma, T) > 0)


def test_call_theta_negative_without_dividends():
    assert np.all(theta_call(SPOTS, K, r, sigma, T) < 0)


def test_deep_itm_european_put_can_have_positive_theta():
    assert theta_put(50.0, K, r, sigma, T) > 0


def test_gamma_peaks_near_the_money():
    g = gamma(SPOTS, K, r, sigma, T)
    assert 90 <= SPOTS[np.argmax(g)] <= 105


def test_atm_gamma_grows_as_expiry_approaches():
    maturities = np.array([1.0, 0.25, 0.01])
    assert np.all(np.diff(gamma(S0, K, r, sigma, maturities)) > 0)


# --- the Black-Scholes PDE written with Greeks ---

def test_black_scholes_pde_holds():
    # theta + 1/2 sigma^2 S^2 gamma + r S delta - r C = 0
    C = bs_call(SPOTS, K, r, sigma, T)
    pde = (theta_call(SPOTS, K, r, sigma, T)
           + 0.5 * sigma**2 * SPOTS**2 * gamma(SPOTS, K, r, sigma, T)
           + r * SPOTS * delta_call(SPOTS, K, r, sigma, T)
           - r * C)
    assert np.allclose(pde, 0.0, atol=1e-10)
