"""Step 4: Plain LSTM baseline (point prediction, MSE loss, early stopping on Val-A)."""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass(frozen=True)
class TrainConfig:
    hidden: int = 64
    layers: int = 2
    dropout: float = 0.2
    lr: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 64
    max_epochs: int = 100
    patience: int = 15
    grad_clip: float = 1.0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class PlainLSTM(nn.Module):
    def __init__(self, n_feat: int, hidden: int = 64, layers: int = 2, p: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            n_feat, hidden, layers, batch_first=True, dropout=p if layers > 1 else 0.0
        )
        self.drop = nn.Dropout(p)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        h = self.drop(out[:, -1])
        return self.head(h).squeeze(-1)


def _make_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    ds = TensorDataset(
        torch.as_tensor(X, dtype=torch.float32),
        torch.as_tensor(y, dtype=torch.float32),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def train_plain_lstm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val_a: np.ndarray,
    y_val_a: np.ndarray,
    seed: int = 0,
    cfg: TrainConfig = TrainConfig(),
) -> tuple[PlainLSTM, dict]:
    """Train PlainLSTM on Train with early stopping on Val-A MSE."""
    set_seed(seed)
    device = torch.device(cfg.device)
    model = PlainLSTM(X_train.shape[-1], cfg.hidden, cfg.layers, cfg.dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.MSELoss()

    train_loader = _make_loader(X_train, y_train, cfg.batch_size, shuffle=True)
    x_val_a = torch.as_tensor(X_val_a, dtype=torch.float32, device=device)
    y_val_a_tensor = torch.as_tensor(y_val_a, dtype=torch.float32, device=device)

    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    bad_epochs = 0

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x_batch), y_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(x_val_a), y_val_a_tensor).item())

        if val_loss < best_loss - 1e-7:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, {"best_val_a_mse": best_loss, "best_epoch": best_epoch}


@torch.no_grad()
def predict_plain_lstm(
    model: PlainLSTM,
    X: np.ndarray,
    batch_size: int = 256,
    device: str | None = None,
) -> np.ndarray:
    dev = torch.device(device) if device else next(model.parameters()).device
    model.eval()
    preds = []
    for i in range(0, len(X), batch_size):
        xb = torch.as_tensor(X[i : i + batch_size], dtype=torch.float32, device=dev)
        preds.append(model(xb).cpu().numpy())
    return np.concatenate(preds, axis=0).astype(np.float64)
