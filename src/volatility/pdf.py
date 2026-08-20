import numpy as np
from risk.greeks import bs_price

class RiskNeutralPDF:
    @staticmethod
    def breeden_litzenberger(K: np.ndarray, T: float, r: float, S: float, sigma: np.ndarray) -> np.ndarray:
        C = bs_price(S, K, T, r, sigma, 'call')
        
        pdf = np.zeros_like(K)
        for i in range(1, len(K)-1):
            dk1 = K[i] - K[i-1]
            dk2 = K[i+1] - K[i]
            pdf[i] = ( (C[i+1] - C[i])/dk2 - (C[i] - C[i-1])/dk1 ) / (0.5 * (dk1 + dk2))
            
        pdf = pdf * np.exp(r * T)
        pdf = np.clip(pdf, 0, None)
        return pdf
