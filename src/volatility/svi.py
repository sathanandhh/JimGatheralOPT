import numpy as np
from scipy.optimize import minimize
from typing import Tuple

class SVICalibrator:
    @staticmethod
    def svi_raw(k: np.ndarray, a: float, b: float, rho: float, m: float, sigma: float) -> np.ndarray:
        return a + b * (rho * (k - m) + np.sqrt((k - m)**2 + sigma**2))

    @staticmethod
    def calibrate(k: np.ndarray, w: np.ndarray) -> Tuple[float, float, float, float, float]:
        def objective(params):
            a, b, rho, m, sigma = params
            penalty = 0.0
            if b * (1 + abs(rho)) >= 4:
                penalty += 1000.0 * (b * (1 + abs(rho)) - 4)
            if a + b * sigma * np.sqrt(1 - rho**2) < 0:
                penalty += 1000.0 * abs(a + b * sigma * np.sqrt(1 - rho**2))
            
            model_w = SVICalibrator.svi_raw(k, a, b, rho, m, sigma)
            return np.sum((model_w - w)**2) + penalty

        atm_vol = np.interp(0, k, w)
        a0 = atm_vol * 0.8
        b0 = 0.1
        rho0 = -0.2
        m0 = 0.0
        sigma0 = 0.1
        
        bounds = [(0, None), (0, None), (-0.999, 0.999), (None, None), (0.001, None)]
        res = minimize(objective, x0=[a0, b0, rho0, m0, sigma0], bounds=bounds, method='SLSQP')
        
        return tuple(res.x)
