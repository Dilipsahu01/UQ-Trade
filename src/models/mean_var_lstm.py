"""Steps 5-6: Mean-Variance LSTM for A1 (MC-Dropout) and A2 (Deep Ensemble)."""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .lstm_plain import TrainConfig, _make_loader, set_seed


class MeanVarLSTM(nn.Module):
    def __init__(self, n_feat: int, hidden: int = 64, layers: int = 2, p: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            n_feat, hidden, layers, batch_first=True, dropout=p if layers > 1 else 0.0
        )
        self.drop = nn.Dropout(p)
        self.head = nn.Linear(hidden, 2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out, _ = self.lstm(x)
        h = self.drop(out[:, -1])
        mu, raw = self.head(h).chunk(2, dim=-1)
        var = F.softplus(raw) + 1e-6
        return mu.squeeze(-1), var.squeeze(-1)


def gaussian_nll_loss(mu: torch.Tensor, var: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return 0.5 * (torch.log(var) + (y - mu).pow(2) / var).mean()


@dataclass
class UQPrediction:
    mu: np.ndarray       # predictive mean
    u_a: np.ndarray      # aleatoric variance (mean of variances)
    u_e: np.ndarray      # epistemic variance (variance of means, ddof=0)
    u_tot: np.ndarray    # total variance = u_a + u_e


def _enable_mc_dropout(model: nn.Module) -> None:
    """Keep dropout active (including inter-layer LSTM dropout) while leaving any norm layers in eval."""
    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.LSTM)):
            m.train()


def train_mean_var_lstm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val_a: np.ndarray,
    y_val_a: np.ndarray,
    seed: int = 0,
    cfg: TrainConfig = TrainConfig(),
) -> tuple[MeanVarLSTM, dict]:
    """Train one MeanVarLSTM member with early stopping on Val-A Gaussian NLL."""
    set_seed(seed)
    device = torch.device(cfg.device)
    model = MeanVarLSTM(X_train.shape[-1], cfg.hidden, cfg.layers, cfg.dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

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
            mu, var = model(x_batch)
            loss = gaussian_nll_loss(mu, var, y_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            mu_val_a, var_val_a = model(x_val_a)
            val_loss = float(gaussian_nll_loss(mu_val_a, var_val_a, y_val_a_tensor).item())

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
    return model, {"best_val_a_nll": best_loss, "best_epoch": best_epoch}


@torch.no_grad()
def predict_single_eval(
    model: MeanVarLSTM,
    X: np.ndarray,
    batch_size: int = 256,
    device: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic forward pass (dropout OFF) for one ensemble member."""
    dev = torch.device(device) if device else next(model.parameters()).device
    model.eval()
    mus, vars_ = [], []
    for i in range(0, len(X), batch_size):
        xb = torch.as_tensor(X[i : i + batch_size], dtype=torch.float32, device=dev)
        mu, var = model(xb)
        mus.append(mu.cpu().numpy())
        vars_.append(var.cpu().numpy())
    return np.concatenate(mus).astype(np.float64), np.concatenate(vars_).astype(np.float64)


@torch.no_grad()
def predict_mc_dropout(
    model: MeanVarLSTM,
    X: np.ndarray,
    n_passes: int = 100,
    batch_size: int = 256,
    seed: int = 0,
    device: str | None = None,
) -> UQPrediction:
    """Architecture A1: T stochastic forward passes with dropout ON."""
    set_seed(seed)
    dev = torch.device(device) if device else next(model.parameters()).device
    _enable_mc_dropout(model)

    n = len(X)
    mu_samples = np.empty((n_passes, n), dtype=np.float64)
    var_samples = np.empty((n_passes, n), dtype=np.float64)

    for t in range(n_passes):
        mus, vars_ = [], []
        for i in range(0, n, batch_size):
            xb = torch.as_tensor(X[i : i + batch_size], dtype=torch.float32, device=dev)
            mu, var = model(xb)
            mus.append(mu.cpu().numpy())
            vars_.append(var.cpu().numpy())
        mu_samples[t] = np.concatenate(mus)
        var_samples[t] = np.concatenate(vars_)

    model.eval()
    return decompose_mixture(mu_samples, var_samples)


def train_deep_ensemble(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val_a: np.ndarray,
    y_val_a: np.ndarray,
    seeds: list[int] | tuple[int, ...] = (0, 1, 2, 3, 4),
    cfg: TrainConfig = TrainConfig(),
) -> tuple[list[MeanVarLSTM], list[dict]]:
    """Train M independently initialized MeanVarLSTM members (shared by A1 and A2)."""
    models, logs = [], []
    for s in seeds:
        m, info = train_mean_var_lstm(X_train, y_train, X_val_a, y_val_a, seed=s, cfg=cfg)
        info["seed"] = s
        models.append(m)
        logs.append(info)
    return models, logs


def predict_deep_ensemble(
    models: list[MeanVarLSTM],
    X: np.ndarray,
    batch_size: int = 256,
    device: str | None = None,
) -> UQPrediction:
    """Architecture A2: combine M deterministic member predictions via Law of Total Variance."""
    mus, vars_ = [], []
    for m in models:
        mu_m, var_m = predict_single_eval(m, X, batch_size=batch_size, device=device)
        mus.append(mu_m)
        vars_.append(var_m)
    return decompose_mixture(np.stack(mus, axis=0), np.stack(vars_, axis=0))


def decompose_mixture(mu_samples: np.ndarray, var_samples: np.ndarray) -> UQPrediction:
    """Valdenegro-Toro / Law of Total Variance decomposition over axis 0 (M samples/members)."""
    mu = mu_samples.mean(axis=0)
    u_a = var_samples.mean(axis=0)
    u_e = mu_samples.var(axis=0, ddof=0)
    u_tot = u_a + u_e
    return UQPrediction(mu=mu, u_a=u_a, u_e=u_e, u_tot=u_tot)
