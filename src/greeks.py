from scipy.stats import norm
import numpy as np
from src.black_scholes import d1, d2
from src.discount_factor import discount_factor

def delta_call(S0, K, r, sigma, T):
    return norm.cdf(d1(S0, K, r, sigma, T))

def delta_put(S0, K, r, sigma, T):
    return norm.cdf(d1(S0, K, r, sigma, T))-1

def gamma(S0, K, r, sigma, T):
    return norm.pdf(d1(S0, K, r, sigma, T))/(S0*sigma*np.sqrt(T))

def vega(S0, K, r, sigma, T):
    return S0*norm.pdf(d1(S0, K, r, sigma, T))*np.sqrt(T)

def theta_call(S0, K, r, sigma, T):
    return -S0*norm.pdf(d1(S0, K, r, sigma, T))*sigma/(2*np.sqrt(T))-r*K*discount_factor(r,T)*norm.cdf(d2(S0, K, r, sigma, T))

def theta_put(S0, K, r, sigma, T):
    return theta_call(S0, K, r, sigma, T) + r*K*discount_factor(r,T)

