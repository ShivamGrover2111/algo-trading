import sys, os
sys.path.append(os.path.dirname(__file__))

from data.fetch_data import fetch_stock_data
from models.hmm_model import train_hmm
from models.lstm_model import train_lstm
from models.dqn_agent import DQNAgent
from environment.trading_env import TradingEnv
import numpy as np

EPISODES = 200   # More episodes = better learning

def main():
    print("="*50)
    print("  Algorithmic Trading RL — Training Pipeline")
    print("="*50)

    # Step 1: Fetch data
    print("\n[1/4] Fetching stock data...")
    fetch_stock_data("TCS.NS", period="2y")

    # Step 2: Train HMM (AML)
    print("\n[2/4] Training HMM for market regime detection...")
    train_hmm()

    # Step 3: Train LSTM (DL)
    print("\n[3/4] Training LSTM for price prediction...")
    train_lstm(epochs=50)   # More epochs for LSTM too

    # Step 4: Train DQN agent (AML + DL)
    print("\n[4/4] Training DQN trading agent...")
    env   = TradingEnv()
    state, _ = env.reset()
    agent = DQNAgent(
        state_size=len(state),
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.997,   # Much slower decay — agent explores longer
        gamma=0.99,            # Higher discount — thinks more long term
        lr=5e-4,
        batch_size=64
    )

    best_worth = 0
    rewards_history = []
    for ep in range(1, EPISODES+1):
        state, _ = env.reset()
        total_reward = 0
        done = False
        while not done:
            action = agent.act(state)
            next_state, reward, done, _, _ = env.step(action)
            agent.remember(state, action, reward, next_state, done)
            agent.replay()
            state = next_state
            total_reward += reward

        if ep % 10 == 0:
            agent.update_target()

        # Save best model
        if env.net_worth > best_worth:
            best_worth = env.net_worth
            agent.save("models/dqn_best.pth")

        rewards_history.append(total_reward)
        if ep % 10 == 0:
            avg = sum(rewards_history[-10:]) / 10
            print(f"  Episode {ep:3d}/{EPISODES} | "
                  f"Net Worth: ₹{env.net_worth:,.0f} | "
                  f"Avg Reward(10): {avg:.3f} | "
                  f"Epsilon: {agent.epsilon:.3f}")

    agent.save()
    print("\nAll models trained and saved!")
    print(f"Best net worth achieved : ₹{best_worth:,.0f}")
    print(f"Final net worth         : ₹{env.net_worth:,.0f}  "
          f"(started with ₹{env.initial_balance:,})")

if __name__ == "__main__":
    main()