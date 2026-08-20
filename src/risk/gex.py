import pandas as pd
import numpy as np
from risk.greeks import bs_gamma

class GammaExposure:
    @staticmethod
    def calculate_gex(df: pd.DataFrame, S: float, T: float, r: float, sigma_col: str = 'IV') -> pd.DataFrame:
        df = df.copy()
        df['Gamma'] = 0.0
        
        for idx, row in df.iterrows():
            if pd.notna(row[sigma_col]):
                df.loc[idx, 'Gamma'] = bs_gamma(S, row['Strike'], T, r, row[sigma_col])
                
        df['Sign'] = np.where(df['Type'] == 'Call', 1, -1)
        df['GEX'] = df['Gamma'] * df['OI'] * 100 * S * (S / 10000) * df['Sign']
        return df
