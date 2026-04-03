# -----------------------------
# Ornstein-Uhlenbeck Process 
# -----------------------------

import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# -----------------------------
# 1. Load financial data
# -----------------------------
ticker1 = 'HDFCBANK.NS'
ticker2 = 'ICICIBANK.NS'

# Download closing prices
data1 = yf.download(ticker1, start='2021-07-01', end='2022-07-01')['Close']
data2 = yf.download(ticker2, start='2021-07-01', end='2022-07-01')['Close']

# Make sure both are DataFrames
df1 = pd.DataFrame(data1)
df2 = pd.DataFrame(data2)

# Align dates: keep only dates where both tickers have data
df = df1.join(df2, how='inner', lsuffix='_1', rsuffix='_2')

# Compute spread
spread = (df.iloc[:,0] - df.iloc[:,1]).dropna()

# Convert to 1D float array for minimize
x_data = spread.values.astype(float)

if len(spread) == 0:
    raise ValueError("Spread is empty. Check tickers or date range.")

# -----------------------------
# 2. Define negative log-likelihood for discrete OU
# -----------------------------
def ou_neg_log_likelihood(params, x, dt=1):
    theta, mu, sigma = params
    n = len(x)
    x_next = x[1:]
    x_prev = x[:-1]
    
    pred_mean = x_prev + theta*(mu - x_prev)*dt
    pred_var = sigma**2 * dt
    
    loglik = -0.5 * np.sum((x_next - pred_mean)**2 / pred_var + np.log(2*np.pi*pred_var))
    return -loglik

# -----------------------------
# 3. Initial parameter guesses
# -----------------------------
init_params = [0.1, x_data.mean(), x_data.std()]

# -----------------------------
# 4. Fit OU model
# -----------------------------
res = minimize(
    ou_neg_log_likelihood, 
    init_params, 
    args=(x_data,), 
    bounds=[(0,None), (None,None), (0,None)]
)

theta_hat, mu_hat, sigma_hat = res.x

print("Estimated OU parameters:")
print("Mean reversion speed θ:", theta_hat)
print("Long-term mean μ:", mu_hat)
print("Volatility σ:", sigma_hat)

# -----------------------------
# 5. Plot spread and estimated mean
# -----------------------------
plt.figure(figsize=(12,5))
plt.plot(spread, label='Spread')
plt.axhline(mu_hat, color='red', linestyle='--', label='Estimated μ')
plt.title('Spread between HDFC Bank and ICICI Bank')
plt.xlabel('Date')
plt.ylabel('Price Spread')
plt.legend()
plt.show()

# -----------------------------
# 6. Simulate fitted OU path
# -----------------------------
dt = 1
n_steps = len(spread)
sim_X = np.zeros(n_steps)
sim_X[0] = x_data[0]

for t in range(1, n_steps):
    sim_X[t] = sim_X[t-1] + theta_hat*(mu_hat - sim_X[t-1])*dt + sigma_hat*np.random.normal()

plt.figure(figsize=(12,5))
plt.plot(spread, label='Actual Spread')
plt.plot(sim_X, label='Simulated OU path', alpha=0.7)
plt.axhline(mu_hat, color='red', linestyle='--', label='Estimated μ')
plt.title('Actual vs Simulated OU Process')
plt.xlabel('Date')
plt.ylabel('Price Spread')
plt.legend()
plt.show()