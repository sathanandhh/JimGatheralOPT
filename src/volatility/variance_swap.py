import numpy as np
from risk.greeks import bs_price

class VarianceSwap:
    @staticmethod
    def fair_variance(K: np.ndarray, T: float, r: float, S: float, sigma: np.ndarray) -> float:
        F = S * np.exp(r * T)
        calls = K >= F
        puts = K <= F
        
        integrand = np.zeros_like(K, dtype=float)
        integrand[calls] = bs_price(S, K[calls], T, r, sigma[calls], 'call') / (K[calls]**2)
        integrand[puts] = bs_price(S, K[puts], T, r, sigma[puts], 'put') / (K[puts]**2)
        
        integral = np.trapz(integrand, K)
        fair_var = (2 / T) * integral * np.exp(r * T)
        return fair_var
