import numpy as np
import pandas as pd

class RealizedVolatility:
    @staticmethod
    def close_to_close(log_returns: pd.Series, window: int = 20) -> float:
        return log_returns.tail(window).std() * np.sqrt(252)
        
    @staticmethod
    def parkinson(hist: pd.DataFrame, window: int = 20) -> float:
        hl = np.log(hist['High'] / hist['Low'])
        sigma = np.sqrt((hl**2).rolling(window).mean() / (4 * np.log(2)))
        return float(sigma.iloc[-1] * np.sqrt(252))
