import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces

# AML - Custom RL Environment (OpenAI Gym style)

class TradingEnv(gym.Env):
    """
    Custom stock trading environment.
    Actions: 0 = Hold, 1 = Buy, 2 = Sell
    State  : last 20 days of [Close, Return, MA10, MA50, Std10]
    """
    def __init__(self, csv_path="data/stock_data.csv", window=20, initial_balance=10000):
        super(TradingEnv, self).__init__()
        df = pd.read_csv(csv_path, index_col=0).dropna()
        self.features = df[['Close','Return','MA10','MA50','Std10']].values
        self.prices   = df['Close'].values
        self.window   = window
        self.initial_balance = initial_balance

        self.action_space      = spaces.Discrete(3)          # Buy / Sell / Hold
        self.observation_space = spaces.Box(                  # window × 5 features
            low=-np.inf, high=np.inf,
            shape=(window * 5,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        self.current_step = self.window
        self.balance      = self.initial_balance
        self.shares_held  = 0
        self.net_worth    = self.initial_balance
        self.trades       = []
        return self._get_obs(), {}

    def _get_obs(self):
        window_data = self.features[self.current_step - self.window : self.current_step]
        # Normalize each column 0-1
        obs = (window_data - window_data.min(0)) / (window_data.max(0) - window_data.min(0) + 1e-8)
        return obs.flatten().astype(np.float32)

    def step(self, action):
        price = float(self.prices[self.current_step])

        if action == 1 and self.balance >= price:      # Buy
            shares = self.balance // price
            self.shares_held += shares
            self.balance     -= shares * price
            self.trades.append(('BUY', self.current_step, price))

        elif action == 2 and self.shares_held > 0:     # Sell
            self.balance += self.shares_held * price
            self.trades.append(('SELL', self.current_step, price))
            self.shares_held = 0

        self.net_worth = self.balance + self.shares_held * price
        reward = (self.net_worth - self.initial_balance) / self.initial_balance

        self.current_step += 1
        done = self.current_step >= len(self.prices) - 1
        return self._get_obs(), reward, done, False, {}