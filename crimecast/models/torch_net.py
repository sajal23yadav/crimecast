"""A PyTorch count model, trained with the Poisson negative log-likelihood.

Why it is here: it is an independent check that the GBM's advantage comes from
the features rather than from one library's inductive bias, and it is the hook
for sequence models later (the lag block is already a fixed-length window, so
swapping the MLP for a temporal CNN or GRU touches one class).

The network predicts log-rate and the loss is exp(log_rate) - y * log_rate,
which is the Poisson NLL up to a constant. Predicting in log space keeps rates
positive without a clamp.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from ..config import MODEL, SEED, ModelConfig


class PoissonNet(nn.Module):
    def __init__(self, n_features: int, hidden: int = 96):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )
        self.register_buffer("mu", torch.zeros(n_features))
        self.register_buffer("sigma", torch.ones(n_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net((x - self.mu) / self.sigma).squeeze(-1)  # log-rate


class TorchForecaster:
    name = "torch_poisson"

    def __init__(self, cfg: ModelConfig = MODEL):
        self.cfg = cfg
        self.net: PoissonNet | None = None
        self.columns: list[str] = []

    def fit(
        self, train: pd.DataFrame, columns: list[str], verbose: bool = False
    ) -> "TorchForecaster":
        torch.manual_seed(SEED)
        self.columns = columns
        X = train[columns].to_numpy(dtype=np.float32)
        y = train["y"].to_numpy(dtype=np.float32)
        self.net = PoissonNet(X.shape[1], self.cfg.torch_hidden)
        self.net.mu.copy_(torch.tensor(X.mean(0)))
        sd = X.std(0)
        sd[sd < 1e-6] = 1.0
        self.net.sigma.copy_(torch.tensor(sd))

        Xt, yt = torch.tensor(X), torch.tensor(y)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.cfg.torch_lr, weight_decay=1e-5)
        n, batch = len(Xt), 4096
        for epoch in range(self.cfg.torch_epochs):
            perm = torch.randperm(n)
            total = 0.0
            for i in range(0, n, batch):
                idx = perm[i : i + batch]
                log_rate = self.net(Xt[idx])
                # Poisson NLL, numerically stable in log space.
                loss = (torch.exp(log_rate) - yt[idx] * log_rate).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(loss.detach()) * len(idx)
            if verbose and (epoch + 1) % 20 == 0:
                print(f"    epoch {epoch + 1:3d}  poisson nll {total / n:.4f}")
        return self

    @torch.no_grad()
    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        if self.net is None:
            raise RuntimeError("model not fitted")
        self.net.eval()
        X = torch.tensor(rows[self.columns].to_numpy(dtype=np.float32))
        return torch.exp(self.net(X)).numpy().astype(float)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": self.net.state_dict(), "columns": self.columns}, path)
