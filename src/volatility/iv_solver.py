import numpy as np
from scipy.optimize import brentq
from risk.greeks import bs_price

class IVSolver:
    @staticmethod
    def calculate_iv(price: float, S: float, K: float, T: float, r: float, option_type: str = 'call') -> float:
        def objective(sigma):
            return bs_price(S, K, T, r, sigma, option_type) - price
        
        try:
            iv = brentq(objective, 0.001, 5.0)
            return float(iv)
        except ValueError:
            return np.nan
