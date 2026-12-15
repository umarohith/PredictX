import os
import joblib
import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

def create_sliding_windows(df, feature_cols, window_size=30, is_test=False):
    X_list, y_list = [], []
    for _, group in df.groupby("unit_id"):
        data = group[feature_cols].values
        rul = group["RUL"].values
        if len(data) < window_size:
            continue
        if is_test:
            X_list.append(data[-window_size:])
            y_list.append(rul[-1])
        else:
            for i in range(len(data) - window_size + 1):
                X_list.append(data[i : i + window_size])
                y_list.append(rul[i + window_size - 1])
    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.float32)

class RULLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=dropout
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(-1)

def train_rul_model(window_size=30, epochs=25, batch_size=64, lr=1e-3):
    train_df = pd.read_csv("data/processed/train_FD001_processed.csv")
    test_df = pd.read_csv("data/processed/test_FD001_processed.csv")
    feature_cols = joblib.load("models/fd001_features.pkl")

    X_train, y_train = create_sliding_windows(train_df, feature_cols, window_size, is_test=False)
    X_test, y_test = create_sliding_windows(test_df, feature_cols, window_size, is_test=True)

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train), torch.tensor(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )

    model = RULLSTM(input_dim=len(feature_cols)).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    mlflow.set_experiment("PredictX_RUL_Estimation")
    with mlflow.start_run(run_name="PyTorch_LSTM_FD001"):
        mlflow.log_params({"window_size": window_size, "epochs": epochs, "lr": lr, "device": str(device)})

        for epoch in range(1, epochs + 1):
            model.train()
            train_loss = 0.0
            for bx, by in train_loader:
                bx, by = bx.to(device), by.to(device)
                optimizer.zero_grad()
                preds = model(bx)
                loss = criterion(preds, by)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * len(bx)

            if epoch % 5 == 0 or epoch == epochs:
                model.eval()
                with torch.no_grad():
                    test_preds = model(torch.tensor(X_test).to(device)).cpu().numpy()
                    test_rmse = float(np.sqrt(np.mean((test_preds - y_test) ** 2)))
                print(f"Epoch {epoch:02d}/{epochs} | Train MSE: {train_loss/len(X_train):.2f} | Test RMSE: {test_rmse:.2f} cycles")

        mlflow.log_metric("test_rmse", test_rmse)
        os.makedirs("models", exist_ok=True)
        torch.save(model.state_dict(), "models/rul_lstm.pt")
        print("Saved models/rul_lstm.pt successfully.")

if __name__ == "__main__":
    train_rul_model()
