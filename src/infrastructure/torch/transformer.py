"""Compact Transformer encoder with the shared step-wise decoder."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from src.infrastructure.torch.blocks import (
    StaticEmbeddings,
    StepDecoder,
    repeat_over_time,
)
from src.infrastructure.torch.dims import ModelDims

# Base of the sinusoidal position frequencies (Vaswani et al., 2017).
POSITION_BASE = 10_000.0


def sinusoidal_positions(length: int, d_model: int) -> torch.Tensor:
    """Fixed sine / cosine position encodings [length, d_model] (no parameters)."""
    position = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    frequency = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32)
        * (-math.log(POSITION_BASE) / d_model)
    )
    encoding = torch.zeros(length, d_model)
    encoding[:, 0::2] = torch.sin(position * frequency)
    encoding[:, 1::2] = torch.cos(position * frequency[: d_model // 2])
    return encoding


class TransformerForecaster(nn.Module):
    """Self-attention over the past window, then the shared step-wise decoder.

    Each past day (features + static embeddings) is projected to ``d_model``
    and given a fixed sinusoidal position. Every position of the window is at
    or before the origin, so attention needs no causal mask. The output at the
    last past step (the origin) is ``h_enc``, as for the GRU: both encoders
    hand the shared decoder the same kind of summary, and the most recent day
    attends to the whole window.
    """

    def __init__(
        self,
        dims: ModelDims,
        d_model: int,
        num_heads: int,
        num_layers: int,
        feedforward_dim: int,
        dropout: float,
        embedding_dim: int,
        decoder_hidden: int,
    ) -> None:
        super().__init__()
        self.static = StaticEmbeddings(dims.cardinalities, embedding_dim)
        self.projection = nn.Linear(dims.n_past + self.static.output_size, d_model)
        self.register_buffer(
            "positions", sinusoidal_positions(dims.lookback, d_model), persistent=False
        )
        layer = nn.TransformerEncoderLayer(
            d_model,
            num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            batch_first=True,
            # Pre-normalisation trains more stably for small models without warm-up.
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(d_model)
        self.decoder = StepDecoder(
            d_model, dims.n_future, self.static.output_size, decoder_hidden, dropout
        )

    def encode(self, past_x: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        """Encoder output for every past step: [B, lookback, d_model]."""
        inputs = torch.cat([past_x, repeat_over_time(static, past_x.shape[1])], dim=2)
        hidden = self.projection(inputs) + self.positions
        return self.norm(self.encoder(hidden))

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        static = self.static(batch["static_ids"])
        h_enc = self.encode(batch["past_x"], static)[:, -1]
        return self.decoder(h_enc, batch["future_x"], static)


def build_transformer(
    model_config: dict[str, Any], dims: ModelDims
) -> TransformerForecaster:
    """Transformer forecaster with the sizes of a model config."""
    return TransformerForecaster(
        dims,
        d_model=model_config["d_model"],
        num_heads=model_config["num_heads"],
        num_layers=model_config["num_layers"],
        feedforward_dim=model_config["feedforward_dim"],
        dropout=model_config["dropout"],
        embedding_dim=model_config["embedding_dim"],
        decoder_hidden=model_config["decoder_hidden"],
    )
