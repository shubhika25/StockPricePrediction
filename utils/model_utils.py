import torch
from torch import nn, optim
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset
from datetime import date

from utils.data_utils import fetch_stock_data
from utils.io_utils import load_model_and_scaler, save_model_and_scaler

# ===============================
# LSTM Model
# ===============================
class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=32, num_layers=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


# ===============================
# Data Preparation
# ===============================
def prepare_data(df, seq_len, scaler=None):
    data = df[['Close']].values
    if scaler is None:
        scaler = MinMaxScaler()
        data = scaler.fit_transform(data)
    else:
        data = scaler.transform(data)

    X, y = [], []
    for i in range(seq_len, len(data)):
        X.append(data[i - seq_len:i])
        y.append(data[i, 0])

    X_tensor = torch.tensor(np.array(X), dtype=torch.float32)
    y_tensor = torch.tensor(np.array(y), dtype=torch.float32)
    loader = DataLoader(TensorDataset(X_tensor, y_tensor), batch_size=32, shuffle=True)
    return loader, scaler


# ===============================
# Model Training
# ===============================
def train_model(model, train_loader, epochs=30, lr=0.001):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X_batch).squeeze(), y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(train_loader):.6f}")


# ===============================
# Model Loading / Retraining Logic
# ===============================
def load_or_train_model(symbol, retrain=False, seq_len=20):
    model, scaler, meta = load_model_and_scaler(symbol, LSTMModel)
    today_str = str(date.today())

    if model is not None and not retrain:
        if meta and meta.get("trained_until") == today_str:
            print(f"✅ Using cached model for {symbol} (trained on {meta['trained_until']})")
            return model, scaler, meta
        else:
            print(f"⚠️ Model for {symbol} is outdated. Retraining with latest data...")

    print(f"⚙️ Training new model for {symbol}...")
    df = fetch_stock_data(symbol, period="1y")
    train_loader, scaler = prepare_data(df, seq_len)
    model = LSTMModel()
    train_model(model, train_loader, epochs=30)
    save_model_and_scaler(symbol, model, scaler)
    meta = {"symbol": symbol, "trained_until": today_str}
    print(f"✅ Model trained & saved for {symbol} ({today_str})")
    return model, scaler, meta


# ===============================
# Prediction
# ===============================
def predict_future(model, scaler, symbol, days=7, seq_len=20):
    model.eval()
    df = fetch_stock_data(symbol, period="6mo")
    data = df[['Close']].values
    scaled = scaler.transform(data)
    seq = scaled[-seq_len:]
    preds = []

    for _ in range(days):
        seq_tensor = torch.tensor(seq.reshape(1, seq_len, 1), dtype=torch.float32)
        with torch.no_grad():
            pred = model(seq_tensor).item()
        preds.append(pred)
        seq = np.append(seq[1:], pred).reshape(seq_len, 1)

    preds = scaler.inverse_transform(np.array(preds).reshape(-1, 1)).flatten()
    return preds
