import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

# AML Module 4 - Hidden Markov Models

def train_hmm(csv_path="data/stock_data.csv", n_states=3):
    df = pd.read_csv(csv_path, index_col=0)
    df = df.dropna(subset=['Return'])
    returns = df['Return'].values.reshape(-1, 1)

    model = GaussianHMM(n_components=n_states, covariance_type="diag", n_iter=100)
    model.fit(returns)

    hidden_states = model.predict(returns)
    df['Market_Regime'] = hidden_states

    # Label regimes: 0=Bear, 1=Sideways, 2=Bull (by mean return)
    means = [returns[hidden_states == i].mean() for i in range(n_states)]
    regime_labels = {np.argsort(means)[0]: 'Bear',
                     np.argsort(means)[1]: 'Sideways',
                     np.argsort(means)[2]: 'Bull'}
    df['Regime_Label'] = df['Market_Regime'].map(regime_labels)

    df.to_csv("data/stock_data.csv")
    print("HMM training complete. Market regimes saved.")
    print(df['Regime_Label'].value_counts())
    return model, df

if __name__ == "__main__":
    train_hmm()