import numpy as np
import pytest

from src.black_scholes import bs_call, bs_put
from src.bounds import call_bounds
from src.discount_factor import discount_factor
from src.parity import parity_gap
from src.payoffs import call_payoff, put_payoff

S0, K, r, sigma, T = 100.0, 100.0, 0.04, 0.2, 1.0

# grid of spots and strikes used by several tests
SPOTS = np.linspace(50, 150, 41)
STRIKES = np.array([80.0, 100.0, 120.0])


# --- reference values ---

def test_call_reference_value():
    # d1 = 0.3, d2 = 0.1 -> C = 100 N(0.3) - 100 e^{-0.04} N(0.1)
    assert bs_call(S0, K, r, sigma, T) == pytest.approx(9.9251, abs=1e-4)


def test_put_reference_value():
    assert bs_put(S0, K, r, sigma, T) == pytest.approx(6.0040, abs=1e-4)


def test_higher_vol_reference_value():
    assert bs_call(S0, K, r, 0.4, T) == pytest.approx(17.5783, abs=1e-4)


def test_textbook_example():
    # Hull, Options, Futures and Other Derivatives: S=42, K=40, r=10%, sigma=20%, T=6 months
    assert bs_call(42.0, 40.0, 0.10, 0.2, 0.5) == pytest.approx(4.76, abs=1e-2)
    assert bs_put(42.0, 40.0, 0.10, 0.2, 0.5) == pytest.approx(0.81, abs=1e-2)


# --- no-arbitrage relations ---

@pytest.mark.parametrize("k", STRIKES)
def test_put_call_parity_holds_exactly(k):
    C = bs_call(SPOTS, k, r, sigma, T)
    P = bs_put(SPOTS, k, r, sigma, T)
    assert np.allclose(parity_gap(C, P, SPOTS, k, r, T), 0.0, atol=1e-10)


@pytest.mark.parametrize("k", STRIKES)
def test_call_within_bounds(k):
    C = bs_call(SPOTS, k, r, sigma, T)
    lower, upper = call_bounds(SPOTS, k, r, T)
    assert np.all(C >= lower - 1e-12)
    assert np.all(C <= upper)


@pytest.mark.parametrize("k", STRIKES)
def test_put_within_bounds(k):
    # max(K e^{-rT} - S0, 0) <= P <= K e^{-rT}
    P = bs_put(SPOTS, k, r, sigma, T)
    pv_strike = k * discount_factor(r, T)
    assert np.all(P >= np.maximum(pv_strike - SPOTS, 0) - 1e-12)
    assert np.all(P <= pv_strike)


# --- monotonicity ---

def test_call_increases_with_spot_put_decreases():
    assert np.all(np.diff(bs_call(SPOTS, K, r, sigma, T)) > 0)
    assert np.all(np.diff(bs_put(SPOTS, K, r, sigma, T)) < 0)


def test_call_decreases_with_strike():
    strikes = np.linspace(50, 150, 41)
    assert np.all(np.diff(bs_call(S0, strikes, r, sigma, T)) < 0)


def test_both_increase_with_vol():
    # vega > 0: convex payoff, the downside is capped
    vols = np.linspace(0.05, 1.0, 20)
    assert np.all(np.diff(bs_call(S0, K, r, vols, T)) > 0)
    assert np.all(np.diff(bs_put(S0, K, r, vols, T)) > 0)


def test_call_increases_with_maturity():
    # no dividends: a longer call is worth more
    maturities = np.linspace(0.1, 5.0, 20)
    assert np.all(np.diff(bs_call(S0, K, r, sigma, maturities)) > 0)


# --- limit cases ---

def test_near_expiry_price_is_payoff():
    # at the money, time value ~ 0.4 * S0 * sigma * sqrt(T) ~ 1e-4, hence the tolerance
    tiny_T = 1e-10
    assert np.allclose(bs_call(SPOTS, K, r, sigma, tiny_T), call_payoff(SPOTS, K), atol=1e-3)
    assert np.allclose(bs_put(SPOTS, K, r, sigma, tiny_T), put_payoff(SPOTS, K), atol=1e-3)


def test_zero_vol_limit_is_discounted_intrinsic():
    # no randomness: S_T = S0 e^{rT}, so C = max(S0 - K e^{-rT}, 0)
    tiny_sigma = 1e-8
    expected = np.maximum(SPOTS - K * discount_factor(r, T), 0)
    assert np.allclose(bs_call(SPOTS, K, r, tiny_sigma, T), expected, atol=1e-6)


def test_deep_in_the_money_call_behaves_like_forward():
    assert bs_call(1000.0, K, r, sigma, T) == pytest.approx(1000.0 - K * discount_factor(r, T))


def test_deep_out_of_the_money_call_is_worthless():
    assert bs_call(1.0, K, r, sigma, T) == pytest.approx(0.0, abs=1e-12)


# --- consistency with Monte Carlo ---

def test_matches_monte_carlo():
    rng = np.random.default_rng(0)
    m = 400_000
    S_T = S0 * np.exp((r - sigma**2 / 2) * T + sigma * np.sqrt(T) * rng.standard_normal(m))
    discounted = discount_factor(r, T) * call_payoff(S_T, K)
    mc_price = discounted.mean()
    std_error = discounted.std() / np.sqrt(m)
    # within 4 standard errors
    assert abs(mc_price - bs_call(S0, K, r, sigma, T)) < 4 * std_error


# --- numpy behaviour ---

def test_vectorized_shape():
    assert bs_call(SPOTS, K, r, sigma, T).shape == SPOTS.shape
    assert bs_put(SPOTS, K, r, sigma, T).shape == SPOTS.shape
