import numpy as np
from scipy.stats import norm

def d1(S: float, K: float, T: float, r: float, sigma: float) -> float:
    return (np.log(S / K) + (r + sigma**2 / 2) * T) / (sigma * np.sqrt(T))

def bs_price(S: float, K: float, T: float, r: float, sigma: float, option_type: str = 'call') -> float:
    if T <= 0 or sigma <= 0:
        return max(S - K, 0.0) if option_type == 'call' else max(K - S, 0.0)
    d_1 = d1(S, K, T, r, sigma)
    d_2 = d_1 - sigma * np.sqrt(T)
    if option_type == 'call':
        return S * norm.cdf(d_1) - K * np.exp(-r * T) * norm.cdf(d_2)
    else:
        return K * np.exp(-r * T) * norm.cdf(-d_2) - S * norm.cdf(-d_1)

def bs_delta(S: float, K: float, T: float, r: float, sigma: float, option_type: str = 'call') -> float:
    d_1 = d1(S, K, T, r, sigma)
    if option_type == 'call':
        return norm.cdf(d_1)
    return norm.cdf(d_1) - 1

def bs_gamma(S: float, K: float, T: float, r: float, sigma: float) -> float:
    d_1 = d1(S, K, T, r, sigma)
    return norm.pdf(d_1) / (S * sigma * np.sqrt(T))

def bs_vega(S: float, K: float, T: float, r: float, sigma: float) -> float:
    d_1 = d1(S, K, T, r, sigma)
    return S * norm.pdf(d_1) * np.sqrt(T)
