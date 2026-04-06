import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# DL Module 4 - LSTM (Long Short Term Memory)

SEQ_LEN = 20

def create_sequences(data, seq_len=SEQ_LEN):
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i:i+seq_len])
        y.append(data[i+seq_len])
    return np.array(X), np.array(y)

class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, dropout=0.2):
        super(LSTMModel, self).__init__()
        # DL Module 2 - Dropout regularization
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

def train_lstm(csv_path="data/stock_data.csv", epochs=30):
    df = pd.read_csv(csv_path, index_col=0)
    prices = df['Close'].values.astype(float)

    # Normalize
    min_p, max_p = prices.min(), prices.max()
    prices_norm = (prices - min_p) / (max_p - min_p)

    X, y = create_sequences(prices_norm)
    X_t = torch.FloatTensor(X).unsqueeze(-1)
    y_t = torch.FloatTensor(y).unsqueeze(-1)

    dataset = TensorDataset(X_t, y_t)
    loader  = DataLoader(dataset, batch_size=32, shuffle=True)

    model     = LSTMModel()
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(epochs):
        total_loss = 0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if (epoch+1) % 5 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(loader):.5f}")

    torch.save(model.state_dict(), "models/lstm_weights.pth")
    print("LSTM model saved to models/lstm_weights.pth")
    return model, min_p, max_p

if __name__ == "__main__":
    train_lstm()