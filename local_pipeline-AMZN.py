import os
import sys
import matplotlib.pyplot as plt

# --- MONKEY PATCH: Fix outdated matplotlib plt.grid(b=True) syntax ---
original_grid = plt.grid
def patched_grid(*args, **kwargs):
    # If the old code passes 'b' as a keyword argument, map it to 'visible'
    if 'b' in kwargs:
        kwargs['visible'] = kwargs.pop('b')
    return original_grid(*args, **kwargs)

# Overwrite the global pyplot grid function before importing the repo engine
plt.grid = patched_grid
# --------------------------------------------------------------------

import importlib
FinGAN = importlib.import_module("Fin-GAN-online")

def start_local_training():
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

    h, l, pred = 1, 10, 1
    n_epochs = 5         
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
    
    tickers = ['AMZN']   

    print("=== Launching Engine on Discretized Dataset Structure ===")
    for ticker in tickers:
        df_temp, corr_val = FinGAN.FinGAN_combos(
            ticker, base_path + "/", modelsloc, plotsloc, dataloc, etflistloc,
            vl_later, lrg, lrd, n_epochs, ngrad, h, l, pred, ngpu, tanh_coeff,
            tr, vl, z_dim, hid_d, hid_g, checkpoint_epoch, batch_size, diter, plot
        )
        
    print("\n=== DONE: SUCCESS ===")

if __name__ == "__main__":
    start_local_training()