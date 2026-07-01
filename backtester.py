import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def run_portfolio_backtest():
    base_path = os.getcwd()
    allocation_path = os.path.join(base_path, "final_portfolio_allocation.csv")
    
    if not os.path.exists(allocation_path):
        print("Error: Missing strategy target allocation matrix.")
        return
        
    # 1. Load weights allocation framework
    alloc_df = pd.read_csv(allocation_path, index_col=0)
    tickers = list(alloc_df.index)
    positions = alloc_df['Target_Position_Size'].to_dict()
    
    print("=== Launching GraFiN Portfolio Backtest Engine ===")
    
    # 2. Extract historical pricing columns to compute continuous returns
    returns_dict = {}
    for ticker in tickers:
        file_path = os.path.join(base_path, f"{ticker}.csv")
        if os.path.exists(file_path):
            df = pd.read_csv(file_path)
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date').set_index('date')
            # Calculating log returns using AdjClose prices
            returns_dict[ticker] = np.log(df['AdjClose'] / df['AdjClose'].shift(1))
            
    # Combine returns into a unified matrix layout
    returns_df = pd.DataFrame(returns_dict).dropna()
    
    # 3. Apply position vectors mathematically to isolate daily portfolio return streams
    portfolio_daily_returns = np.zeros(len(returns_df))
    for ticker in tickers:
        if ticker in returns_df.columns:
            portfolio_daily_returns += returns_df[ticker].values * positions[ticker]
            
    # Compute cumulative performance metrics over historical series
    cumulative_strategy_returns = np.exp(np.cumsum(portfolio_daily_returns)) - 1
    cumulative_bench_returns = np.exp(np.cumsum(returns_df.mean(axis=1).values)) - 1
    
    # 4. Calculate Risk-Adjusted Quantitative Metrics
    ann_factor = 252 # Standard trading days per annum
    mean_return = np.mean(portfolio_daily_returns) * ann_factor
    volatility = np.std(portfolio_daily_returns) * np.sqrt(ann_factor)
    sharpe_ratio = mean_return / volatility if volatility > 0 else 0
    
    print("\n" + "-"*50)
    print("=== BACKTEST METRICS SUMMARY ===")
    print(f"  -> Annualized Portfolio Expected Return : {mean_return*100:.2f}%")
    print(f"  -> Annualized Realized Volatility Layer : {volatility*100:.2f}%")
    print(f"  -> Optimized Graph Sharpe Ratio Metric  : {sharpe_ratio:.4f}")
    print("-"*50)
    
    # 5. Export Performance Equity Curves Plot
    plt.figure(figsize=(12, 6))
    plt.plot(returns_df.index, cumulative_strategy_returns * 100, label='GraFiN Optimized Strategy (Alpha)', color='blue', lw=2)
    plt.plot(returns_df.index, cumulative_bench_returns * 100, label='Equal Weight Benchmark (Beta)', color='gray', linestyle='--')
    plt.title('GraFiN Structural Topology Portfolio Backtest Performance')
    plt.xlabel('Timeline Engine')
    plt.ylabel('Cumulative Performance Return (%)')
    plt.legend()
    plt.grid(visible=True, linestyle=':', alpha=0.6)
    
    plot_output_path = os.path.join(base_path, "Results/portfolio_equity_curve.png")
    plt.savefig(plot_output_path)
    print(f"\n[SUCCESS] Performance equity curve plot exported to: {plot_output_path}")

if __name__ == "__main__":
    run_portfolio_backtest()