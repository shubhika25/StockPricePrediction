import os
import joblib
import torch
import json
from datetime import date

# ===============================
# File path helpers
# ===============================
def get_paths(symbol):
    safe_symbol = symbol.replace('.', '_')
    model_path = f"models/{safe_symbol}.pt"
    scaler_path = f"scalers/{safe_symbol}_scaler.pkl"
    meta_path = f"models/{safe_symbol}_meta.json"
    return model_path, scaler_path, meta_path


# ===============================
# Save / Load model and scaler
# ===============================
def save_model_and_scaler(symbol, model, scaler):
    os.makedirs("models", exist_ok=True)
    os.makedirs("scalers", exist_ok=True)
    model_path, scaler_path, meta_path = get_paths(symbol)

    # Save PyTorch model and scaler
    torch.save(model.state_dict(), model_path)
    joblib.dump(scaler, scaler_path)

    # Save metadata
    meta = {"symbol": symbol, "trained_until": str(date.today())}
    with open(meta_path, "w") as f:
        json.dump(meta, f)


def load_model_and_scaler(symbol, model_class):
    model_path, scaler_path, meta_path = get_paths(symbol)
    if os.path.exists(model_path) and os.path.exists(scaler_path):
        model = model_class()
        model.load_state_dict(torch.load(model_path, map_location="cpu"))
        model.eval()
        scaler = joblib.load(scaler_path)

        meta = None
        if os.path.exists(meta_path):
            with open(meta_path, "r") as f:
                meta = json.load(f)

        return model, scaler, meta
    return None, None, None
