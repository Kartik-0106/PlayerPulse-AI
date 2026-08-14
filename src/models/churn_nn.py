"""
PyTorch feed-forward neural network for churn prediction, with:
- configurable hidden layers + dropout
- weighted BCE loss for class imbalance
- early stopping on validation PR-AUC
- a thin sklearn-compatible wrapper (`TorchChurnClassifier`) so it can be
  evaluated/compared uniformly alongside sklearn models and served via the API.
"""
from __future__ import annotations
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import average_precision_score

from src.config import get_settings
from src.logger import logger

settings = get_settings()
torch.manual_seed(settings.random_seed)


class ChurnNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list[int], dropout: float = 0.3):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class TorchChurnClassifier(BaseEstimator, ClassifierMixin):
    """sklearn-compatible wrapper around ChurnNet for uniform pipeline usage."""

    def __init__(self, hidden_dims=None, dropout=0.3, lr=1e-3, epochs=50,
                 batch_size=256, early_stopping_patience=7, pos_weight=None, device=None):
        cfg = settings.get("models", "churn", "neural_net", default={})
        self.hidden_dims = hidden_dims or cfg.get("hidden_dims", [128, 64, 32])
        self.dropout = dropout if dropout is not None else cfg.get("dropout", 0.3)
        self.lr = lr or cfg.get("lr", 1e-3)
        self.epochs = epochs or cfg.get("epochs", 50)
        self.batch_size = batch_size or cfg.get("batch_size", 256)
        self.early_stopping_patience = early_stopping_patience or cfg.get("early_stopping_patience", 7)
        self.pos_weight = pos_weight
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_: ChurnNet | None = None
        self.classes_ = np.array([0, 1])

    def fit(self, X, y, X_val=None, y_val=None):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        input_dim = X.shape[1]
        self.model_ = ChurnNet(input_dim, self.hidden_dims, self.dropout).to(self.device)

        if self.pos_weight is None:
            n_pos = max(y.sum(), 1)
            n_neg = max(len(y) - y.sum(), 1)
            pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32).to(self.device)
        else:
            pos_weight = torch.tensor([self.pos_weight], dtype=torch.float32).to(self.device)

        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.lr, weight_decay=1e-5)

        train_ds = TensorDataset(torch.tensor(X), torch.tensor(y))
        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)

        has_val = X_val is not None and y_val is not None
        if has_val:
            X_val_t = torch.tensor(np.asarray(X_val, dtype=np.float32)).to(self.device)
            y_val_arr = np.asarray(y_val)

        best_score, best_state, patience_ctr = -np.inf, None, 0

        for epoch in range(self.epochs):
            self.model_.train()
            epoch_loss = 0.0
            for xb, yb in train_loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                logits = self.model_(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * xb.size(0)
            epoch_loss /= len(train_ds)

            if has_val:
                self.model_.eval()
                with torch.no_grad():
                    val_proba = torch.sigmoid(self.model_(X_val_t)).cpu().numpy()
                val_score = average_precision_score(y_val_arr, val_proba) if len(np.unique(y_val_arr)) > 1 else 0.0
                logger.debug(f"[NN] epoch {epoch+1}/{self.epochs} loss={epoch_loss:.4f} val_pr_auc={val_score:.4f}")
                if val_score > best_score:
                    best_score, best_state, patience_ctr = val_score, copy.deepcopy(self.model_.state_dict()), 0
                else:
                    patience_ctr += 1
                    if patience_ctr >= self.early_stopping_patience:
                        logger.info(f"[NN] early stopping at epoch {epoch+1} (best val_pr_auc={best_score:.4f})")
                        break
            else:
                logger.debug(f"[NN] epoch {epoch+1}/{self.epochs} loss={epoch_loss:.4f}")

        if best_state is not None:
            self.model_.load_state_dict(best_state)
        return self

    def predict_proba(self, X):
        self.model_.eval()
        X = np.asarray(X, dtype=np.float32)
        with torch.no_grad():
            logits = self.model_(torch.tensor(X).to(self.device))
            p1 = torch.sigmoid(logits).cpu().numpy()
        return np.column_stack([1 - p1, p1])

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

    def save(self, path: str):
        torch.save({
            "state_dict": self.model_.state_dict(),
            "hidden_dims": self.hidden_dims,
            "dropout": self.dropout,
            "input_dim": self.model_.net[0].in_features,
        }, path)
        logger.info(f"Torch churn model saved to {path}")

    @classmethod
    def load(cls, path: str, device=None):
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(path, map_location=device)
        clf = cls(hidden_dims=ckpt["hidden_dims"], dropout=ckpt["dropout"], device=device)
        clf.model_ = ChurnNet(ckpt["input_dim"], ckpt["hidden_dims"], ckpt["dropout"]).to(device)
        clf.model_.load_state_dict(ckpt["state_dict"])
        clf.model_.eval()
        return clf
