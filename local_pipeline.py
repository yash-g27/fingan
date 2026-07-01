import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --- Matplotlib patch ---
original_grid = plt.grid
def patched_grid(*args, **kwargs):
    if 'b' in kwargs:
        kwargs['visible'] = kwargs.pop('b')
    return original_grid(*args, **kwargs)
plt.grid = patched_grid
# ------------------------

import importlib
FinGAN = importlib.import_module("Fin-GAN-online")

def build_full_graph_matrix():
    base_path = os.getcwd()
    dataloc = ""                          
    etflistloc = "stocks-etfs-list.csv"   
    
    modelsloc = os.path.join(base_path, "TrainedModels/")
    plotsloc = os.path.join(base_path, "Plots/")
    resultsloc = os.path.join(base_path, "Results/")
    pnlloc = os.path.join(base_path, "PnLs/") 

    os.makedirs(modelsloc, exist_ok=True)
    os.makedirs(plotsloc, exist_ok=True)
    os.makedirs(resultsloc, exist_ok=True)
    os.makedirs(pnlloc, exist_ok=True) 

    # Core Parameters
    h, l, pred = 1, 10, 1
    n_epochs = 5         # Light run for structural sanity
    ngpu = 0             
    tanh_coeff = 100
    z_dim, hid_d, hid_g = 8, 8, 8
    checkpoint_epoch = 2
    batch_size = 100
    diter = 1
    tr, vl = 0.8, 0.1
    lrg, lrd = 0.0001, 0.0001
    vl_later = True
    ngrad = 25
    plot = False
    
    # Expanding to all available sample tickers from our data generator
    tickers = ['AMZN', 'AZO', 'BBY', 'BWA', 'CCL']   
    print(f"=== Starting Training for Asset Universe: {tickers} ===")
    
    # Step 1: Train all experts sequentially
    for ticker in tickers:
        print(f"\n>>> Training Expert Model for: {ticker} ...")
        _ = FinGAN.FinGAN_combos(
            ticker, base_path + "/", modelsloc, plotsloc, dataloc, etflistloc,
            vl_later, lrg, lrd, n_epochs, ngrad, h, l, pred, ngpu, tanh_coeff,
            tr, vl, z_dim, hid_d, hid_g, checkpoint_epoch, batch_size, diter, plot
        )
        
    print("\n" + "="*40)
    print("ALL EXPERTS TRAINED. NOW COLLECTING CROSS-SIGNALS...")
    print("="*40)
    
    # Step 2: Dummy representation of matrix mapping placeholder
    # Next step we will write the exact transfer tensor collector function
    print(f"Successfully generated trained state weights for {len(tickers)} nodes.")
    print("Ready for graph optimization weights extraction.")

if __name__ == "__main__":
    build_full_graph_matrix()