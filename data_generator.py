import os
import pandas as pd
import yfinance as yf
from tqdm import tqdm

def download_local_universe():
    base_path = os.getcwd()
    mapping_path = os.path.join(base_path, 'stocks-etfs-list.csv')
    
    if not os.path.exists(mapping_path):
        print("❌ Error: stocks-etfs-list.csv local folder mein nahi mili!")
        return
        
    mapping_df = pd.read_csv(mapping_path)
    mapping_df.columns = [col.strip() for col in mapping_df.columns]
    
    unique_stocks = mapping_df['ticker_x'].dropna().unique().tolist()
    unique_etfs = mapping_df['SectorTicker'].dropna().unique().tolist()
    all_tickers = list(set(unique_stocks + unique_etfs))
    
    print(f"📡 Local Universe Detected: {len(unique_stocks)} Stocks & {len(unique_etfs)} ETFs.")
    print("⏳ Downloading data via yfinance...")
    
    # auto_adjust=False explicit rakh rahe hain taaki 'Adj Close' column generate ho
    raw_data = yf.download(all_tickers, start="2015-01-01", end="2025-12-31", auto_adjust=False, progress=False)
    
    generated_count = 0
    for ticker in tqdm(all_tickers, desc="Saving CSVs locally"):
        try:
            # Multi-index header check handle karne ke liye fallback handling
            if isinstance(raw_data.columns, pd.MultiIndex):
                open_p = raw_data['Open'][ticker]
                close_p = raw_data['Close'][ticker]
                adj_close_p = raw_data['Adj Close'][ticker]
            else:
                open_p = raw_data['Open']
                close_p = raw_data['Close']
                adj_close_p = raw_data['Adj Close']
                
            adj_factor = adj_close_p / close_p
            adj_open_p = open_p * adj_factor
            
            records = []
            for date in adj_close_p.index:
                adj_c = adj_close_p.loc[date]
                adj_o = adj_open_p.loc[date]
                
                if pd.isna(adj_c) or pd.isna(adj_o):
                    continue
                    
                records.append({
                    'date': date.strftime('%Y-%m-%d'),
                    'TICKER': ticker,
                    'AdjClose': float(adj_c),
                    'AdjOpen': float(adj_o)
                })
                
            ticker_df = pd.DataFrame(records)
            if len(ticker_df) > 100:
                ticker_df.to_csv(os.path.join(base_path, f"{ticker}.csv"), index=False)
                generated_count += 1
        except Exception:
            continue
            
    print(f"\n✅ SUCCESS: Local data ready! {generated_count} files generated.")

if __name__ == "__main__":
    download_local_universe()