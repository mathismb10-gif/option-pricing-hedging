from scipy.stats import norm
import numpy as np
from src.discount_factor import discount_factor

def d1(S0,K,r,sigma,T):
    return (np.log(S0/K)+(r+(sigma**2)/2)*T)/(sigma*np.sqrt(T))

def d2(S0,K,r,sigma,T):
    return d1(S0,K,r,sigma,T) - sigma*np.sqrt(T)

def bs_call(S0, K, r, sigma, T):
    D1 = d1(S0,K,r,sigma,T)
    D2 = D1 - sigma*np.sqrt(T)
    return S0*norm.cdf(D1)-K*discount_factor(r,T)*norm.cdf(D2)

def bs_put(S0,K,r,sigma,T):
    D1 = d1(S0,K,r,sigma,T)
    D2 = D1 - sigma*np.sqrt(T)
    return K*discount_factor(r,T)*norm.cdf(-D2)-S0*norm.cdf(-D1)

