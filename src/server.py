import json
import sys
from pathlib import Path

# Add src directory to path so MCP can resolve local modules when run as a script
sys.path.append(str(Path(__file__).resolve().parent))

from mcp.server.fastmcp import FastMCP
from data_ingestion.yfinance_fetcher import YahooFetcher
from data_ingestion.nse_chain_parser import NSEChainParser

mcp = FastMCP("VolSurfaceMCPServer")

@mcp.tool()
def get_equity_data(ticker: str) -> str:
    """
    Fetches market data, multi-window Realized Volatility, 
    and Historical/CVaR risk metrics for an Indian equity via YahooFinance.
    """
    fetcher = YahooFetcher(ticker)
    md = fetcher.fetch_market_data()
    if "error" in md:
        return json.dumps({"error": md["error"]})
    
    risk = fetcher.compute_risk_metrics(md["history"], position_cr=2.0)
    
    result = {
        "ticker": ticker,
        "price": md.get("price"),
        "pe": md.get("pe"),
        "beta": md.get("beta"),
        "realized_volatility": {
            "10d": risk.get("rv_10d"),
            "20d": risk.get("rv_20d"),
            "60d": risk.get("rv_60d"),
            "90d": risk.get("rv_90d")
        },
        "risk_2cr_position": {
            "historical_var_99": risk.get("hist_var_inr"),
            "cvar_99": risk.get("cvar_inr")
        }
    }
    return json.dumps(result, default=str, indent=2)

@mcp.tool()
def parse_option_chain_csv(file_path: str) -> str:
    """
    Parses an NSE option chain CSV (e.g. NIFTY/ BANKNIFTY), handles Indian
    number formatting, cleans missing data, and validates put-call parity bounds.
    """
    parser = NSEChainParser()
    try:
        df = parser.clean_csv(file_path)
        return df.to_json(orient="records", indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})

if __name__ == "__main__":
    mcp.run()
