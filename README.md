# GraFiN: Structural Topology Portfolio Optimization via Fin-GAN & Lasso Regularization

An advanced quantitative finance framework that scales portfolio allocation across a multi-asset universe (261 Tickers & Sector ETFs) using Generative Adversarial Networks (GANs) for synthetic return simulation and Lasso Regression for sparse structural graph alignment.

---

## Key Framework Features

* **Scaled Asset Universe:** Production-ready data ingestion engine tracking 261 high-liquidity stocks mapped across 9 Macro Sector ETFs via the Yahoo Finance API.
* **Fin-GAN Simulation Engine:** Deep learning generative framework (`Fin-GAN-online.py`) optimized to model synthetic price paths, market regimes, and tail risk volatility structures.
* **Lasso Topology Extraction ($L_1$ Regularization):** Replicates academic baseline methodologies by training cross-asset returns via Lasso Regression. This naturally eliminates noise, forces mathematical sparsity, and constructs a robust directional sign matrix.
* **Graph Centrality Allocation:** Translates directional net-influence vectors and network centrality scores directly into long/short target portfolio position sizes.
