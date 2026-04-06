import yfinance as yf
import pandas as pd
import os

def fetch_stock_data(ticker="TCS.NS", period="2y"):
    print(f"Downloading {ticker} data...")
    df = yf.download(ticker, period=period)
    df.dropna(inplace=True)

    # Feature engineering (AML - feature selection)
    df['Return'] = df['Close'].pct_change()
    df['MA10']   = df['Close'].rolling(10).mean()
    df['MA50']   = df['Close'].rolling(50).mean()
    df['Std10']  = df['Close'].rolling(10).std()
    df.dropna(inplace=True)

    os.makedirs("data", exist_ok=True)
    df.to_csv("data/stock_data.csv")
    print(f"Saved {len(df)} rows to data/stock_data.csv")
    return df

if __name__ == "__main__":
    df = fetch_stock_data()
    print(df.tail())
