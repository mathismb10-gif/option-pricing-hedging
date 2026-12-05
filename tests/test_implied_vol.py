import numpy as np
import pytest

from src.black_scholes import bs_call, bs_put
from src.implied_vol import implied_vol

S0, K, r, T = 100.0, 100.0, 0.04, 1.0


def test_reference_value():
    # BS call at sigma = 25.43% is worth 12
    assert implied_vol(12.0, S0, K, r, T) == pytest.approx(0.25425, abs=1e-4)


# --- round trip: sigma -> price -> sigma ---

@pytest.mark.parametrize("sigma", [0.05, 0.2, 0.5, 1.0])
@pytest.mark.parametrize("strike", [80.0, 100.0, 120.0])
def test_round_trip_call(sigma, strike):
    price = bs_call(S0, strike, r, sigma, T)
    assert implied_vol(price, S0, strike, r, T) == pytest.approx(sigma, abs=1e-6)


@pytest.mark.parametrize("sigma", [0.05, 0.2, 0.5, 1.0])
@pytest.mark.parametrize("strike", [80.0, 100.0, 120.0])
def test_round_trip_put(sigma, strike):
    price = bs_put(S0, strike, r, sigma, T)
    assert implied_vol(price, S0, strike, r, T, option_type="put") == pytest.approx(sigma, abs=1e-6)


@pytest.mark.parametrize("maturity", [7 / 365, 30 / 365, 0.5, 2.0])
def test_round_trip_various_maturities(maturity):
    price = bs_call(S0, K, r, 0.3, maturity)
    assert implied_vol(price, S0, K, r, maturity) == pytest.approx(0.3, abs=1e-6)


# --- call and put with the same strike give the same implied vol (parity) ---

def test_call_and_put_give_same_vol():
    C = bs_call(S0, 110.0, r, 0.27, 0.5)
    P = bs_put(S0, 110.0, r, 0.27, 0.5)
    iv_call = implied_vol(C, S0, 110.0, r, 0.5)
    iv_put = implied_vol(P, S0, 110.0, r, 0.5, option_type="put")
    assert iv_call == pytest.approx(iv_put, abs=1e-6)


# --- higher price means higher implied vol (vega > 0) ---

def test_implied_vol_increases_with_price():
    prices = [6.0, 9.0, 12.0, 15.0]
    vols = [implied_vol(p, S0, K, r, T) for p in prices]
    assert np.all(np.diff(vols) > 0)


# --- prices outside no-arbitrage bounds have no solution -> nan ---

def test_call_below_intrinsic_returns_nan():
    # call K=80 is worth at least S0 - K e^{-rT} ~ 23.1
    assert np.isnan(implied_vol(0.5, S0, 80.0, r, T))


def test_call_above_spot_returns_nan():
    assert np.isnan(implied_vol(150.0, S0, K, r, T))


def test_negative_price_returns_nan():
    assert np.isnan(implied_vol(-1.0, S0, K, r, T))


def test_put_above_discounted_strike_returns_nan():
    # put is worth at most K e^{-rT} ~ 96.1
    assert np.isnan(implied_vol(99.0, S0, K, r, T, option_type="put"))


def test_returns_a_float():
    assert isinstance(implied_vol(12.0, S0, K, r, T), float)
