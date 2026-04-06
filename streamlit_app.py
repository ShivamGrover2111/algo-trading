import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from models.dqn_agent import DQNAgent
from environment.trading_env import TradingEnv

st.set_page_config(page_title="AI Trading Agent", page_icon="📈", layout="wide")

st.title("📈 Algorithmic Trading using Reinforcement Learning")
st.markdown("**AML + DL Project Demo** — DQN Agent trading TCS stock")

# Sidebar
st.sidebar.header("⚙️ Settings")
initial_balance = st.sidebar.slider("Initial Balance (₹)", 5000, 50000, 10000, 1000)
ticker = st.sidebar.selectbox("Stock", ["TCS.NS", "INFY.NS", "RELIANCE.NS"])

# Load data
@st.cache_data
def load_data():
    if not os.path.exists("data/stock_data.csv"):
        st.error("Run train.py first!")
        return None
    return pd.read_csv("data/stock_data.csv", index_col=0)

df = load_data()

if df is not None:
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Trading Days", len(df))
    col2.metric("Start Price", f"₹{df['Close'].iloc[0]:.2f}")
    col3.metric("End Price",   f"₹{df['Close'].iloc[-1]:.2f}")

    # Stock price chart
    st.subheader("📊 Stock Price with Market Regimes (HMM)")
    fig, ax = plt.subplots(figsize=(14, 4))
    colors = {'Bull': 'green', 'Bear': 'red', 'Sideways': 'orange'}
    if 'Regime_Label' in df.columns:
        for label, grp in df.groupby('Regime_Label'):
            ax.scatter(grp.index, grp['Close'], c=colors.get(label,'gray'),
                       label=label, s=5, alpha=0.6)
    ax.plot(df.index, df['Close'], color='black', linewidth=0.8, alpha=0.4)
    ax.set_title("Close Price coloured by HMM Market Regime")
    ax.legend(); ax.set_ylabel("Price (₹)")
    plt.xticks(rotation=45, fontsize=7)
    st.pyplot(fig)

    # Run DQN Agent
    st.subheader("🤖 DQN Agent Performance")
    if st.button("▶ Run Agent on Historical Data"):
        with st.spinner("Agent trading..."):
            env   = TradingEnv(initial_balance=initial_balance)
            state, _ = env.reset()
            agent = DQNAgent(state_size=len(state))

            if os.path.exists("models/dqn_weights.pth"):
                agent.load("models/dqn_weights.pth")
                st.success("Loaded trained DQN weights!")
            else:
                st.warning("No trained weights found — using untrained agent.")

            done = False
            net_worths, buy_points, sell_points = [initial_balance], [], []
            while not done:
                action = agent.act(state)
                state, reward, done, _, _ = env.step(action)
                net_worths.append(env.net_worth)
                if env.trades and env.trades[-1][1] == env.current_step - 1:
                    t = env.trades[-1]
                    (buy_points if t[0]=='BUY' else sell_points).append(t[1])

        # Results
        profit = env.net_worth - initial_balance
        pct    = (profit / initial_balance) * 100
        r1, r2, r3 = st.columns(3)
        r1.metric("Final Net Worth", f"₹{env.net_worth:,.0f}")
        r2.metric("Total Profit/Loss", f"₹{profit:,.0f}", f"{pct:.1f}%")
        r3.metric("Total Trades", len(env.trades))

        # Net worth chart
        fig2, ax2 = plt.subplots(figsize=(14, 4))
        ax2.plot(net_worths, color='blue', linewidth=1.2, label='Net Worth')
        ax2.axhline(initial_balance, color='gray', linestyle='--', linewidth=0.8, label='Start')
        ax2.fill_between(range(len(net_worths)), initial_balance, net_worths,
                         where=[n >= initial_balance for n in net_worths],
                         color='green', alpha=0.15)
        ax2.fill_between(range(len(net_worths)), initial_balance, net_worths,
                         where=[n < initial_balance for n in net_worths],
                         color='red', alpha=0.15)
        ax2.set_title("Agent Net Worth Over Time")
        ax2.set_ylabel("₹"); ax2.legend()
        st.pyplot(fig2)

        # Trade log
        if env.trades:
            st.subheader("📋 Trade Log")
            tdf = pd.DataFrame(env.trades, columns=['Action','Step','Price'])
            tdf['Price'] = tdf['Price'].map(lambda x: f"₹{x:.2f}")
            st.dataframe(tdf, use_container_width=True)

st.markdown("---")
st.markdown("**Concepts used:** HMM (AML M4) · LSTM (DL M4) · DQN (AML RL) · Dropout (DL M2) · Autoencoders (DL M5)")