import sys, os
sys.path.append(os.path.dirname(__file__))

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from models.dqn_agent import DQNAgent
from models.lstm_model import LSTMModel, create_sequences, SEQ_LEN
from environment.trading_env import TradingEnv

print("="*55)
print("       PROJECT EVALUATION REPORT")
print("       Algorithmic Trading using RL")
print("="*55)

# ──────────────────────────────────────────
# 1. LSTM ACCURACY METRICS
# ──────────────────────────────────────────
print("\n📈 [1/3] LSTM Price Prediction Metrics")
print("-"*45)

df = pd.read_csv("data/stock_data.csv", index_col=0)
prices = df['Close'].values.astype(float)
min_p, max_p = prices.min(), prices.max()
prices_norm  = (prices - min_p) / (max_p - min_p)

X, y = create_sequences(prices_norm)
X_t  = torch.FloatTensor(X).unsqueeze(-1)

model = LSTMModel()
if os.path.exists("models/lstm_weights.pth"):
    model.load_state_dict(torch.load("models/lstm_weights.pth"))
model.eval()

with torch.no_grad():
    preds_norm = model(X_t).squeeze().numpy()

# Denormalize
preds_actual = preds_norm  * (max_p - min_p) + min_p
y_actual     = y           * (max_p - min_p) + min_p

mae  = np.mean(np.abs(preds_actual - y_actual))
rmse = np.sqrt(np.mean((preds_actual - y_actual)**2))
mape = np.mean(np.abs((y_actual - preds_actual) / y_actual)) * 100
ss_res = np.sum((y_actual - preds_actual)**2)
ss_tot = np.sum((y_actual - y_actual.mean())**2)
r2   = 1 - ss_res / ss_tot

print(f"  MAE  (Mean Absolute Error)       : ₹{mae:.2f}")
print(f"  RMSE (Root Mean Squared Error)   : ₹{rmse:.2f}")
print(f"  MAPE (Mean Abs Percentage Error) : {mape:.2f}%")
print(f"  R²   (R-Squared Score)           : {r2:.4f}  {'✅ Good' if r2>0.85 else '⚠ Needs more training'}")

# Direction accuracy (did it predict up/down correctly?)
actual_dir = np.sign(np.diff(y_actual))
pred_dir   = np.sign(np.diff(preds_actual))
dir_acc    = np.mean(actual_dir == pred_dir) * 100
print(f"  Direction Accuracy               : {dir_acc:.2f}%  (up/down prediction)")

# ──────────────────────────────────────────
# 2. DQN AGENT TRADING METRICS
# ──────────────────────────────────────────
print("\n🤖 [2/3] DQN Agent Trading Metrics")
print("-"*45)

env   = TradingEnv()
reset_result = env.reset()
state = reset_result[0] if isinstance(reset_result, tuple) else reset_result
agent = DQNAgent(state_size=len(state))
if os.path.exists("models/dqn_weights.pth"):
    agent.load("models/dqn_weights.pth")

done = False
net_worths = [env.initial_balance]
actions_taken = []

while not done:
    action = agent.act(state)
    state, reward, done, _, _ = env.step(action)
    net_worths.append(env.net_worth)
    actions_taken.append(action)

net_worths = np.array(net_worths)
initial    = env.initial_balance
final      = env.net_worth
profit     = final - initial
roi        = (profit / initial) * 100

# Buy & hold benchmark
buy_hold_final  = initial * (prices[-1] / prices[env.window])
buy_hold_return = (buy_hold_final - initial) / initial * 100

# Sharpe Ratio
returns_arr = np.diff(net_worths) / net_worths[:-1]
sharpe = (returns_arr.mean() / (returns_arr.std() + 1e-8)) * np.sqrt(252)

# Max Drawdown
peak = np.maximum.accumulate(net_worths)
drawdown = (net_worths - peak) / peak
max_drawdown = drawdown.min() * 100

# Win rate
buy_count  = actions_taken.count(1)
sell_count = actions_taken.count(2)
hold_count = actions_taken.count(0)

print(f"  Initial Balance                  : ₹{initial:,.0f}")
print(f"  Final Net Worth                  : ₹{final:,.0f}")
print(f"  Total Profit / Loss              : ₹{profit:,.0f}  ({roi:.2f}%)")
print(f"  Buy & Hold Return (benchmark)    : {buy_hold_return:.2f}%")
print(f"  Agent vs Buy&Hold                : {'✅ Beat market' if roi > buy_hold_return else '⚠ Below market (need more episodes)'}")
print(f"  Sharpe Ratio                     : {sharpe:.4f}  {'✅ Good' if sharpe > 1 else '⚠ Low'}")
print(f"  Max Drawdown                     : {max_drawdown:.2f}%")
print(f"  Total Trades (Buy)               : {buy_count}")
print(f"  Total Trades (Sell)              : {sell_count}")
print(f"  Hold actions                     : {hold_count}")

# ──────────────────────────────────────────
# 3. HMM REGIME METRICS
# ──────────────────────────────────────────
print("\n🔍 [3/3] HMM Market Regime Summary")
print("-"*45)
if 'Regime_Label' in df.columns:
    counts = df['Regime_Label'].value_counts()
    total  = len(df)
    for label, cnt in counts.items():
        print(f"  {label:<12}: {cnt:>4} days  ({cnt/total*100:.1f}%)")

# ──────────────────────────────────────────
# 4. PLOTS
# ──────────────────────────────────────────
print("\n📊 Generating evaluation charts...")

fig = plt.figure(figsize=(16, 12))
gs  = gridspec.GridSpec(2, 2, figure=fig)
fig.suptitle("Algorithmic Trading RL — Evaluation Report", fontsize=15, fontweight='bold')

# Plot 1: LSTM predictions vs actual
ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(y_actual[-100:],     label='Actual Price',    color='blue',  linewidth=1.5)
ax1.plot(preds_actual[-100:], label='LSTM Predicted',  color='orange', linewidth=1.5, linestyle='--')
ax1.set_title(f"LSTM: Actual vs Predicted (last 100 days)\nR²={r2:.4f} | MAPE={mape:.2f}%")
ax1.set_ylabel("Price (₹)"); ax1.legend(); ax1.grid(alpha=0.3)

# Plot 2: Agent net worth over time
ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(net_worths, color='green', linewidth=1.5, label='Agent Net Worth')
ax2.axhline(initial, color='gray',  linestyle='--', linewidth=1, label=f'Start ₹{initial:,}')
ax2.axhline(buy_hold_final, color='blue', linestyle=':', linewidth=1, label=f'Buy&Hold ₹{buy_hold_final:,.0f}')
ax2.fill_between(range(len(net_worths)), initial, net_worths,
                 where=net_worths >= initial, color='green', alpha=0.15)
ax2.fill_between(range(len(net_worths)), initial, net_worths,
                 where=net_worths < initial,  color='red',   alpha=0.15)
ax2.set_title(f"DQN Agent Net Worth\nFinal: ₹{final:,.0f} | ROI: {roi:.2f}%")
ax2.set_ylabel("₹"); ax2.legend(); ax2.grid(alpha=0.3)

# Plot 3: Action distribution
ax3 = fig.add_subplot(gs[1, 0])
labels = ['Hold', 'Buy', 'Sell']
values = [hold_count, buy_count, sell_count]
colors = ['gray', 'green', 'red']
bars = ax3.bar(labels, values, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
for bar, val in zip(bars, values):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
             str(val), ha='center', fontsize=11, fontweight='bold')
ax3.set_title("Agent Action Distribution")
ax3.set_ylabel("Count"); ax3.grid(axis='y', alpha=0.3)

# Plot 4: HMM regimes on price
ax4 = fig.add_subplot(gs[1, 1])
regime_colors = {'Bull': 'green', 'Bear': 'red', 'Sideways': 'orange'}
if 'Regime_Label' in df.columns:
    for label, grp in df.groupby('Regime_Label'):
        ax4.scatter(range(len(grp)), grp['Close'].values,
                    c=regime_colors.get(label, 'gray'), label=label, s=4, alpha=0.7)
ax4.set_title("HMM Market Regimes on Close Price")
ax4.set_ylabel("Price (₹)"); ax4.legend(); ax4.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("evaluation_report.png", dpi=150, bbox_inches='tight')
plt.close()
print("\n✅ Chart saved as evaluation_report.png — open it to view!")

print("\n" + "="*55)
print("  SUMMARY")
print("="*55)
print(f"  LSTM R² Score       : {r2:.4f}")
print(f"  LSTM Direction Acc  : {dir_acc:.2f}%")
print(f"  Agent ROI           : {roi:.2f}%")
print(f"  Sharpe Ratio        : {sharpe:.4f}")
print(f"  Max Drawdown        : {max_drawdown:.2f}%")
print("="*55)
print("\n✅ Evaluation complete! Use these metrics in your report.\n")