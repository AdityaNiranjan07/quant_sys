import os
import yfinance as yf
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import RobustScaler
import pickle
from config import *
from features import add_features, get_feature_columns
from model import QuantLSTM

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

def create_sequences(X_data, y_data, seq_len):
    X, y = [], []
    for i in range(len(X_data) - seq_len):
        X.append(X_data[i:i+seq_len])
        y.append(y_data[i+seq_len])
    return np.array(X), np.array(y)

def train_stock(ticker):
    print(f"\n{'='*50}")
    print(f"  Training model for {ticker}")
    print(f"{'='*50}")

    print(f"Fetching data...")
    df = yf.download(ticker, start=START_DATE, end=END_DATE, auto_adjust=True)
    df.columns = df.columns.get_level_values(0)
    df = df[["Close", "High", "Low", "Volume"]]
    print(f"Got {len(df)} days of data")

    df = add_features(df)
    feature_cols = get_feature_columns()

    # Scale features with RobustScaler
    feature_scaler = RobustScaler()
    X_scaled = feature_scaler.fit_transform(df[feature_cols].values)

    # Target = next day's return (% change), already in df["returns"]
    y_returns = df["returns"].values

    # Scale returns too
    return_scaler = RobustScaler()
    y_scaled = return_scaler.fit_transform(y_returns.reshape(-1, 1)).flatten()

    # Save scalers
    with open(f"{DATA_DIR}{ticker}_scaler.pkl", "wb") as f:
        pickle.dump(feature_scaler, f)
    with open(f"{DATA_DIR}{ticker}_close_scaler.pkl", "wb") as f:
        pickle.dump(return_scaler, f)

    # Save actual close prices for reconstruction later
    np.save(f"{DATA_DIR}{ticker}_close_prices.npy", df["Close"].values)
    df.to_csv(f"{DATA_DIR}{ticker}_data.csv")

    # Create sequences
    X, y = create_sequences(X_scaled, y_scaled, SEQ_LEN)
    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)

    # 70/15/15 split
    train_end = int(len(X) * 0.70)
    val_end   = int(len(X) * 0.85)

    X_train, y_train = X[:train_end], y[:train_end]
    X_val,   y_val   = X[train_end:val_end], y[train_end:val_end]
    X_test,  y_test  = X[val_end:], y[val_end:]

    print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    input_size = X.shape[2]
    model      = QuantLSTM(input_size=input_size,
                           hidden_size=HIDDEN_SIZE,
                           num_layers=NUM_LAYERS,
                           dropout=DROPOUT)

    optimizer  = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    criterion  = nn.HuberLoss()
    scheduler  = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, patience=10, factor=0.5)

    best_val_loss    = float("inf")
    patience_counter = 0
    EARLY_STOP       = 40

    for epoch in range(EPOCHS):
        model.train()
        permutation = torch.randperm(X_train.size(0))
        epoch_loss  = 0

        for i in range(0, X_train.size(0), BATCH_SIZE):
            indices = permutation[i:i+BATCH_SIZE]
            bX, by  = X_train[indices], y_train[indices]
            optimizer.zero_grad()
            loss = criterion(model(bX), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val), y_val).item()
        scheduler.step(val_loss)

        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch+1:>3}/{EPOCHS} | "
                  f"Train Loss: {epoch_loss:.5f} | "
                  f"Val Loss: {val_loss:.5f}")

        if val_loss < best_val_loss:
            best_val_loss    = val_loss
            torch.save(model.state_dict(), f"{MODEL_DIR}{ticker}_model.pth")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP:
                print(f"Early stopping at epoch {epoch+1}")
                break

    np.save(f"{DATA_DIR}{ticker}_X_test.npy", X_test.numpy())
    np.save(f"{DATA_DIR}{ticker}_y_test.npy", y_test.numpy())
    print(f"✅ {ticker} model saved!")

def main():
    print("🏦 Quant LSTM Training System")
    print(f"Stocks: {TICKERS}")
    print(f"Period: {START_DATE} → {END_DATE}")
    print(f"Features: 21 technical indicators per timestep")

    for ticker in TICKERS:
        train_stock(ticker)

    print(f"\n{'='*50}")
    print("✅ ALL MODELS TRAINED!")
    print(f"{'='*50}")

if __name__ == "__main__":
    main()