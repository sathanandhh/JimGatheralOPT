import yfinance as yf
import numpy as np
import pandas as pd
import math
from typing import Dict, Any

class YahooFetcher:
    def __init__(self, ticker: str):
        self.ticker = ticker
        self._t = yf.Ticker(ticker)

    def fetch_market_data(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"ticker": self.ticker}
        try:
            hist = self._t.history(period="2y", auto_adjust=True)
            if isinstance(hist.columns, pd.MultiIndex):
                hist.columns = hist.columns.get_level_values(0)
            if hist.empty:
                raise ValueError(f"No historical data returned for {self.ticker}")
            out["history"] = hist
            
            info = self._t.info or {}
            out["info"] = info
            out["price"] = (
                info.get("currentPrice") or 
                info.get("regularMarketPrice") or 
                float(hist['Close'].iloc[-1])
            )
            out["market_cap"] = info.get("marketCap")
            out["pe"] = info.get("trailingPE")
            out["pb"] = info.get("priceToBook")
            out["dy"] = (info.get("dividendYield") or 0) * 100
            out["52w_high"] = info.get("fiftyTwoWeekHigh")
            out["52w_low"] = info.get("fiftyTwoWeekLow")
            out["beta"] = info.get("beta")
            out["currency"] = info.get("currency", "INR")
        except Exception as e:
            out["error"] = str(e)
        return out

    def compute_risk_metrics(self, hist: pd.DataFrame, position_cr: float = 2.0) -> Dict[str, Any]:
        risk: Dict[str, Any] = {}
        pos_inr = position_cr * 1_00_00_000
        
        hist = hist.dropna(subset=['Close'])
        log_returns = np.log(hist["Close"] / hist["Close"].shift(1)).dropna()
        
        risk["sigma_daily"] = float(log_returns.std(ddof=1))
        risk["sigma_annual"] = risk["sigma_daily"] * math.sqrt(252)
        
        for window in [10, 20, 60, 90]:
            if len(log_returns) >= window:
                rv = log_returns.tail(window).std(ddof=1) * math.sqrt(252)
                risk[f"rv_{window}d"] = float(rv)
                
        z_99 = 2.326
        risk["param_var_pct"] = z_99 * risk["sigma_daily"]
        risk["param_var_inr"] = risk["param_var_pct"] * pos_inr
        
        var_historical_99 = np.percentile(log_returns, 1)
        risk["hist_var_pct"] = float(var_historical_99)
        risk["hist_var_inr"] = risk["hist_var_pct"] * pos_inr
        
        tail_losses = log_returns[log_returns <= var_historical_99]
        cvar_historical_99 = tail_losses.mean() if not tail_losses.empty else var_historical_99
        risk["cvar_pct"] = float(cvar_historical_99)
        risk["cvar_inr"] = risk["cvar_pct"] * pos_inr
        
        cummax = hist["Close"].cummax()
        drawdowns = (hist["Close"] / cummax) - 1
        risk["max_drawdown"] = float(drawdowns.min())
        
        risk["dma_50"] = hist["Close"].rolling(50).mean().iloc[-1]
        risk["dma_200"] = hist["Close"].rolling(200).mean().iloc[-1]

        return risk
