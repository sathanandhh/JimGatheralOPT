import numpy as np
import pandas as pd
from scipy.stats import norm
from typing import Dict

class VaRCalculator:
    @staticmethod
    def compute_parametric(log_returns: pd.Series, position_inr: float, confidence: float = 0.99) -> Dict[str, float]:
        z = norm.ppf(confidence)
        sigma = log_returns.std()
        var_pct = z * sigma
        return {
            "var_pct": var_pct,
            "var_inr": var_pct * position_inr
        }
        
    @staticmethod
    def compute_historical(log_returns: pd.Series, position_inr: float, confidence: float = 0.99) -> Dict[str, float]:
        var_pct = np.percentile(log_returns, (1 - confidence) * 100)
        tail_losses = log_returns[log_returns <= var_pct]
        cvar_pct = tail_losses.mean()
        return {
            "hist_var_pct": var_pct,
            "hist_var_inr": var_pct * position_inr,
            "cvar_pct": cvar_pct,
            "cvar_inr": cvar_pct * position_inr
        }
