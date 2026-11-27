"""Global GRU encoder with the shared step-wise decoder."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from src.infrastructure.torch.blocks import (
    StaticEmbeddings,
    StepDecoder,
    repeat_over_time,
)
from src.infrastructure.torch.dims import ModelDims


class GRUForecaster(nn.Module):
    """Encode the past window with a GRU, decode each future day with a shared MLP.

    Static embeddings (store, family, type, cluster) are appended to every
    past step, so the encoder knows which series it reads. The final hidden
    state is the summary of the past (``h_enc``) given to the decoder.
    """

    def __init__(
        self,
        dims: ModelDims,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        embedding_dim: int,
        decoder_hidden: int,
    ) -> None:
        super().__init__()
        self.static = StaticEmbeddings(dims.cardinalities, embedding_dim)
        self.encoder = nn.GRU(
            input_size=dims.n_past + self.static.output_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            # PyTorch applies GRU dropout between layers only.
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.decoder = StepDecoder(
            hidden_size, dims.n_future, self.static.output_size, decoder_hidden, dropout
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        past_x = batch["past_x"]
        static = self.static(batch["static_ids"])
        _, hidden = self.encoder(
            torch.cat([past_x, repeat_over_time(static, past_x.shape[1])], dim=2)
        )
        h_enc = self.dropout(hidden[-1])
        return self.decoder(h_enc, batch["future_x"], static)


def build_gru(model_config: dict[str, Any], dims: ModelDims) -> GRUForecaster:
    """GRU forecaster with the sizes of a model config."""
    return GRUForecaster(
        dims,
        hidden_size=model_config["hidden_size"],
        num_layers=model_config["num_layers"],
        dropout=model_config["dropout"],
        embedding_dim=model_config["embedding_dim"],
        decoder_hidden=model_config["decoder_hidden"],
    )
