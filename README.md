# DS340 Option Hedging with Neural Networks

This project compares traditional Black-Scholes delta hedging with neural-network-based hedging strategies for a 30-day European call option.

The notebooks test whether MLP and LSTM policies can learn to rebalance an option hedge while accounting for:

- Stochastic asset prices
- Changing market volatility
- Transaction costs
- Hedge profit-and-loss (P&L) risk
- Real market data

## Project Goal

A hedger sells a call option and dynamically holds shares of the underlying asset.

At maturity:

- The option buyer receives `max(S(T) - K, 0)`.
- The hedging portfolio generates gains from changes in the share position.
- Rebalancing incurs transaction costs.

The final P&L is:

```text
Premium - Option Payoff + Hedging Gains - Transaction Costs
```

The objective is to minimize a P&L risk metric rather than predict option prices directly.

## Repository Contents

- `hedging.ipynb` - Black-Scholes simulation, MLP/LSTM training, loss comparisons, and real SPY evaluation
- `heston.ipynb` - Heston stochastic-volatility simulation and neural hedging experiments
- `fig_pnl_hist.png` - P&L distribution for the simulated Brownian-motion hedging experiment
- `README.md` - Project documentation
- `.gitignore` - Git-excluded files

## Background

### Black-Scholes Hedging

The Black-Scholes delta is:

```text
Delta = CDF(d1)
d1 = [ln(S / K) + 0.5 * sigma^2 * T] / (sigma * sqrt(T))
```

It is used as the main benchmark. The notebooks evaluate Black-Scholes delta using:

- A fixed 20% volatility
- VIX-implied volatility
- Constant Heston long-run volatility
- Realized Heston volatility
- Hidden Heston volatility

### Heston Stochastic Volatility

`heston.ipynb` models price and variance using a Heston-style process:

- `kappa` controls mean reversion of variance.
- `theta` is the long-run variance.
- `xi` controls volatility-of-volatility.
- `rho` introduces correlation between asset and variance shocks.
- `BURN_IN` creates a historical volatility period before the hedge begins.
- Each trading day is simulated using 10 substeps.

Realized volatility is calculated from 10-day windows of log returns and annualized using:

```text
sqrt(252)
```

## Hedging Models

### MLP

The MLP policy maps current features to a hedge position:

- Normalized log-moneyness
- Remaining time
- Previous portfolio position
- Realized or Heston volatility

The output is constrained to `[0, 1]` using a sigmoid layer.

### LSTM

The LSTM processes the observed price, moneyness, time, and volatility sequence. It can learn temporal patterns that a single-period MLP cannot represent.

A position-aware LSTM variant also receives the previous hedge position explicitly, allowing the policy to account for the cost of rebalancing.

## Transaction Costs

Transaction costs are modeled proportionally to the number of shares traded:

```text
Cost = c * absolute(delta change) * Spot Price
```

The project compares:

- `c = 0` - frictionless trading
- `c = 0.001` - 0.1% cost
- `c = 0.005` - 0.5% cost

The learned policies generally reduce turnover under transaction costs.

## Training Objectives

### Mean-Squared P&L

```text
Loss = mean(P&L^2)
```

This rewards a hedge with P&L near zero.

### Variance

```text
Loss = variance(P&L)
```

This minimizes P&L dispersion but does not directly focus on the lower tail.

### Conditional Value-at-Risk

```text
CVaR95 = mean of worst 5% P&L outcomes
```

This emphasizes large losses.

MSE and variance-based objectives are not always equivalent because P&L can have a nonzero mean.

## Main Results

### Geometric Brownian Motion

The `hedging.ipynb` notebook reports:

- Neural policies approaching Black-Scholes performance without transaction costs
- Lower turnover for neural policies at 0.5% transaction costs
- Improved P&L mean and CVaR for neural policies in the cost-aware setting
- Greater noise and tail risk in real SPY data than in the simulated model

### Heston Simulation

The Heston experiment compares MLP, LSTM, and Black-Scholes delta at 0% and 0.5% transaction costs.

A key result is that policies trained directly on P&L can reduce transaction-driven losses and turnover relative to a fixed-volatility Black-Scholes benchmark.

### Real SPY Data

The notebook downloads SPY closing prices and VIX closing values. It divides SPY history from 2005 to 2025 into overlapping 30-trading-day windows and evaluates Black-Scholes and simulated Brownian-motion-trained policies on those windows.

This is a robustness check, not a real-world strategy backtest:

- SPY and VIX data come from Yahoo Finance.
- The models are not retrained on the real SPY windows.
- Dividends and other market frictions are not explicitly modeled.
- Out-of-sample parameter selection is not guaranteed.

## Environment

Required packages:

- Python
- PyTorch
- NumPy
- Pandas
- Matplotlib
- yfinance

Install dependencies:

```bash
python -m pip install torch numpy pandas matplotlib yfinance
```

Start Jupyter:

```bash
jupyter notebook
```

Then open and run the notebooks:

1. `hedging.ipynb`
2. `heston.ipynb`

The Heston notebook can run independently and is the best starting point for stochastic-volatility experiments.

## Reproducibility

The notebooks use PyTorch random-number generators and fixed seeds to make simulations reproducible.

Some Heston and neural-network results are sensitive to:

- Random seeds
- Number of training iterations
- Batch size
- Network initialization
- Optimizer schedule
- Transaction-cost level
- Validation sample size
- Kernel and PyTorch versions

## Notes and Limitations

- The models are trained on synthetic or rolling historical data.
- Performance depends heavily on the simulated market process.
- Models only evlauated on one strike price and maturity date.
- Interest rate is not taken into account.
