import pandas as pd
import numpy as np

class NSEChainParser:
    @staticmethod
    def clean_csv(filepath: str) -> pd.DataFrame:
        df = pd.read_csv(filepath)
        
        for col in df.columns:
            if df[col].dtype == 'object':
                df[col] = df[col].astype(str).str.replace(',', '', regex=False)
                df[col] = df[col].replace('-', np.nan)
                
        num_cols = [c for c in df.columns if 'IV' in c or 'LTP' in c or 'OI' in c or 'Volume' in c or 'Bid' in c or 'Ask' in c or 'Strike' in c or 'Chg' in c]
        for c in num_cols:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors='coerce')
                
        df = df.dropna(subset=['Strike'])
        
        calls = df[['Strike', 'Call OI', 'Call Chg in OI', 'Call Volume', 'Call IV', 'Call LTP', 'Call Chg']].copy()
        calls.columns = ['Strike', 'OI', 'Chg_in_OI', 'Volume', 'IV', 'LTP', 'Chg']
        calls['Type'] = 'Call'
        
        puts = df[['Strike', 'Put OI', 'Put Chg in OI', 'Put Volume', 'Put IV', 'Put LTP', 'Put Chg']].copy()
        puts.columns = ['Strike', 'OI', 'Chg_in_OI', 'Volume', 'IV', 'LTP', 'Chg']
        puts['Type'] = 'Put'
        
        long_df = pd.concat([calls, puts], ignore_index=True)
        long_df = long_df.dropna(subset=['LTP'])
        
        return long_df
