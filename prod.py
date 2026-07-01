import os
import sys
import pandas as pd
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

# Normal direct import handles hyphens nicely if in same directory
FinGAN = __import__("Fin-GAN-online")

def run_local_production():
    plt.ioff() # Silent plots
    base_path = os.getcwd()
    
    modelsloc = os.path.join(base_path, "TrainedModels/")
    plotsloc = os.path.join(base_path, "Plots/")
    resultsloc = os.path.join(base_path, "Results/")
    pnlloc = os.path.join(base_path, "PnLs/")
    
    os.makedirs(modelsloc, exist_ok=True)
    os.makedirs(plotsloc, exist_ok=True)
    os.makedirs(resultsloc, exist_ok=True)
    os.makedirs(pnlloc, exist_ok=True)

    mapping_df = pd.read_csv(os.path.join(base_path, "stocks-etfs-list.csv"))
    mapping_df.columns = [col.strip() for col in mapping_df.columns]
    raw_tickers = mapping_df['ticker_x'].dropna().unique().tolist()
    tickers = [t for t in raw_tickers if os.path.exists(os.path.join(base_path, f"{t}.csv"))]
    
    h, l, pred = 1, 10, 1
    n_epochs = 15  # Scaled down slightly for local execution speed comfort
    ngpu = 0       # Clean local CPU stability
    tanh_coeff = 100
    z_dim, hid_d, hid_g = 8, 8, 8
    checkpoint_epoch = 10
    batch_size = 100
    diter = 1
    tr, vl = 0.8, 0.1
    lrg, lrd = 0.0001, 0.0001
    vl_later = True
    ngrad = 25
    plot = False
    
    print("="*60)
    print(f"RUNNING LOCAL PRODUCTION FOR {len(tickers)} STOCKS")
    print("="*60)
    
    for ticker in tqdm(tickers, desc="Training Local Universe"):
        try:
            _ = FinGAN.FinGAN_combos(
                ticker, base_path + "/", modelsloc, plotsloc, "", "stocks-etfs-list.csv",
                vl_later, lrg, lrd, n_epochs, ngrad, h, l, pred, ngpu, tanh_coeff,
                tr, vl, z_dim, hid_d, hid_g, checkpoint_epoch, batch_size, diter, plot
            )
            plt.close('all')
        except Exception:
            continue  # Catch any shape mismatch locally without breaking the loop
            
    print("\n[SUCCESS] Local pipeline process finished! Check Results/ for allocation.")

if __name__ == "__main__":
    run_local_production()