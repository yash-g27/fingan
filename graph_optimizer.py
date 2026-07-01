import os
import numpy as np
import pandas as pd

def run_graph_portfolio_optimization():
    base_path = os.getcwd()
    matrix_path = os.path.join(base_path, "learned_graph_weights.csv")
    
    if not os.path.exists(matrix_path):
        print(f"Error: Missing learned_graph_weights.csv at {base_path}")
        return
        
    # 1. Load the learned sign matrix
    matrix_df = pd.read_csv(matrix_path, index_col=0)
    tickers = list(matrix_df.index)
    W = matrix_df.values  # Dynamic weight matrix array container
    
    print("=== Launching GraFiN Network Optimization Pipeline ===")
    print(f"Loaded Learned Cross-Signals Matrix for Nodes: {tickers}")
    
    # 2. Graph Sparsification via Edge Filtering Threshold
    # We drop any weak linkages where correlation signal amplitude is low
    threshold = 0.15
    W_sparse = np.where(np.abs(W) >= threshold, W, 0.0)
    
    # Zero out diagonal elements to prevent self-loop bias in node centrality
    np.fill_diagonal(W_sparse, 0.0)
    
    sparse_df = pd.DataFrame(W_sparse, index=tickers, columns=tickers)
    print(f"\n[STEP 1] Sparsified Adjacency Graph Matrix (Threshold >= {threshold}):")
    print(sparse_df.round(4))
    
    # 3. Compute Graph Centrality Vector (Network Influence Metric)
    # Using absolute connectivity row sums as an empirical representation of node significance
    node_influence = np.sum(np.abs(W_sparse), axis=1)
    
    # Normalize the scores so they sum up to 1.0 (Standard probability distribution)
    if np.sum(node_influence) > 0:
        graph_centrality = node_influence / np.sum(node_influence)
    else:
        graph_centrality = np.ones(len(tickers)) / len(tickers)
        
    print("\n" + "-"*50)
    print("[STEP 2] Calculated Graph Centrality Weights Allocation:")
    for ticker, weight in zip(tickers, graph_centrality):
        print(f"  -> Asset Node [{ticker}]: Control Significance Score = {weight:.4f}")
        
    # 4. Generate Final Allocation Vector Model Strategy Targets
    # Portfolio directional position: Sign of average incoming signal scaled by centrality weight
    net_direction = np.sum(W_sparse, axis=0) # Summing column-wise to get net incoming sentiment
    target_positions = np.sign(net_direction) * graph_centrality
    
    allocation_df = pd.DataFrame({
        'Centrality_Weight': graph_centrality,
        'Net_Signal_Direction': np.sign(net_direction),
        'Target_Position_Size': target_positions
    }, index=tickers)
    
    output_allocation_path = os.path.join(base_path, "final_portfolio_allocation.csv")
    allocation_df.to_csv(output_allocation_path)
    
    print("\n" + "="*20 + " FINAL PORTFOLIO STRATEGY GENERATED " + "="*20)
    print(allocation_df.round(4))
    print(f"\nStrategy targets successfully exported to: {output_allocation_path}")

if __name__ == "__main__":
    run_graph_portfolio_optimization()