import numpy as np
from src.black_scholes import *
from scipy.optimize import brentq

def implied_vol(price, S0, K, r, T, option_type="call"):
    a = 1e-6
    b=5
    if option_type == 'call':
        pricer = bs_call
    else :
        pricer = bs_put
    def f(sigma): 
        return pricer(S0, K, r, sigma, T) - price
    if f(a)*f(b)<0:
        return brentq(f,a,b)
    else:
        return np.nan
    
    