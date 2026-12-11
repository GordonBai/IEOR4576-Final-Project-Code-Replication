"""Numerical FT-Transformer for the extension's pooled regression task."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

if TYPE_CHECKING:
    from .extension_models import FitSettings

WIDTH = 32
BATCH_SIZE = 512


class TransformerBlock(nn.Module):
    """Pre-normalized attention and feed-forward blocks with residual connections."""

    def __init__(self, dropout: float) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(WIDTH)
        self.attention = nn.MultiheadAttention(WIDTH, 4, dropout=dropout, batch_first=True)
        self.feed_forward_norm = nn.LayerNorm(WIDTH)
        self.feed_forward = nn.Sequential(
            nn.Linear(WIDTH, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, WIDTH),
        )

    def forward(self, tokens: torch.Tensor, *, cls_only: bool = False) -> torch.Tensor:
        normalized = self.attention_norm(tokens)
        # In the final block only the CLS output feeds the regression head.
        query = normalized[:, :1] if cls_only else normalized
        residual = tokens[:, :1] if cls_only else tokens
        attended, _ = self.attention(query, normalized, normalized, need_weights=False)
        attended = residual + attended
        return attended + self.feed_forward(self.feed_forward_norm(attended))


class NumericTransformer(nn.Module):
    """One learned affine tokenizer per standardized feature and a shared CLS token."""

    def __init__(self, n_features: int, dropout: float) -> None:
        super().__init__()
        self.feature_weight = nn.Parameter(torch.empty(n_features, WIDTH))
        self.feature_bias = nn.Parameter(torch.empty(n_features, WIDTH))
        self.cls_token = nn.Parameter(torch.empty(1, 1, WIDTH))
        for parameter in (self.feature_weight, self.feature_bias, self.cls_token):
            nn.init.uniform_(parameter, -(WIDTH**-0.5), WIDTH**-0.5)
        self.first = TransformerBlock(dropout)
        self.second = TransformerBlock(dropout)
        self.head = nn.Sequential(nn.LayerNorm(WIDTH), nn.GELU(), nn.Linear(WIDTH, 1))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        feature_tokens = values.unsqueeze(-1) * self.feature_weight + self.feature_bias
        tokens = torch.cat((self.cls_token.expand(len(values), -1, -1), feature_tokens), dim=1)
        tokens = self.first(tokens)
        cls = self.second(tokens, cls_only=True)[:, 0, :]
        return self.head(cls).squeeze(-1)


def _device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


def _tensor(values: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(np.ascontiguousarray(values), dtype=torch.float32, device=device)


@torch.inference_mode()
def _predict_tensor(model: NumericTransformer, values: torch.Tensor) -> np.ndarray:
    model.eval()
    return torch.cat([model(batch) for batch in values.split(BATCH_SIZE)]).cpu().numpy()


def predict_transformer(model: NumericTransformer, values: np.ndarray) -> np.ndarray:
    return _predict_tensor(model, _tensor(values, model.feature_weight.device))


def restore_transformer(
    state: dict[str, torch.Tensor],
    n_features: int,
    dropout: float,
    device: str,
) -> NumericTransformer:
    model = NumericTransformer(n_features, dropout)
    model.load_state_dict(state)
    return model.to(_device(device))


def fit_transformer(
    train_x: np.ndarray,
    train_y: np.ndarray,
    parameters: dict[str, Any],
    seed: int,
    settings: FitSettings,
    validation: tuple[np.ndarray, np.ndarray] | None,
    selected_duration: int | None,
) -> tuple[NumericTransformer, int]:
    torch.set_num_threads(settings.workers)
    torch.manual_seed(seed)
    device = _device(settings.ft_device)
    model = NumericTransformer(train_x.shape[1], parameters["dropout"]).to(device)
    protected = {"feature_weight", "feature_bias", "cls_token"}
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        # Biases and normalization parameters are one-dimensional.
        group = no_decay if name in protected or parameter.ndim == 1 else decay
        group.append(parameter)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": parameters["weight_decay"]},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=parameters["learning_rate"],
    )
    xs = _tensor(train_x, device)
    ys = _tensor(train_y, device)
    valid_x = _tensor(validation[0], device) if validation is not None else None
    generator = torch.Generator().manual_seed(seed)
    max_epochs = selected_duration or settings.epochs
    best_mse = float("inf")
    best_state = None
    best_epoch = max_epochs
    for epoch in range(1, max_epochs + 1):
        model.train()
        shuffled = torch.randperm(len(xs), generator=generator).to(device)
        for indices in shuffled.split(BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            forecast = model(xs.index_select(0, indices))
            loss = F.mse_loss(forecast, ys.index_select(0, indices))
            loss.backward()
            optimizer.step()
        if validation is None:
            continue
        forecast = _predict_tensor(model, valid_x)
        error = float(np.mean(np.square(forecast - validation[1], dtype=np.float64)))
        if error < best_mse:
            best_mse, best_epoch = error, epoch
            best_state = {name: p.detach().cpu().clone() for name, p in model.state_dict().items()}
        if epoch % 10 == 0:
            print(f"    FT epoch {epoch} mse={error:.8f} best_epoch={best_epoch}", flush=True)
        if epoch - best_epoch >= settings.ft_patience:
            break
    if validation is not None:
        if best_state is None:
            raise ValueError("FT-Transformer did not produce finite validation forecasts")
        model.load_state_dict(best_state)
    return model, best_epoch
