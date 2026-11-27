"""Building blocks shared by the sequence models (GRU, Transformer).

Sharing the static embeddings and the decoder means two sequence models
differ only in their encoder, so a score difference between them can be
attributed to how the past window is read.
"""

from __future__ import annotations

import torch
from torch import nn


class StaticEmbeddings(nn.Module):
    """One embedding per static column (store, family, type, cluster), concatenated."""

    def __init__(self, cardinalities: tuple[int, ...], embedding_dim: int) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList(
            nn.Embedding(cardinality, embedding_dim) for cardinality in cardinalities
        )
        self.output_size = len(cardinalities) * embedding_dim

    def forward(self, static_ids: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [
                embedding(static_ids[:, i])
                for i, embedding in enumerate(self.embeddings)
            ],
            dim=1,
        )


def repeat_over_time(values: torch.Tensor, steps: int) -> torch.Tensor:
    """[B, F] -> [B, steps, F] without copying memory."""
    return values.unsqueeze(1).expand(-1, steps, -1)


class StepDecoder(nn.Module):
    """MLP shared across the forecast days: [h_enc, future_x_t, static] -> one value per day.

    All days are produced at once (direct, not recursive), so an error on one
    day does not feed into the next.
    """

    def __init__(
        self,
        encoder_size: int,
        n_future: int,
        n_static: int,
        hidden: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(encoder_size + n_future + n_static, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(
        self, h_enc: torch.Tensor, future_x: torch.Tensor, static: torch.Tensor
    ) -> torch.Tensor:
        horizon = future_x.shape[1]
        inputs = torch.cat(
            [
                repeat_over_time(h_enc, horizon),
                future_x,
                repeat_over_time(static, horizon),
            ],
            dim=2,
        )
        return self.network(inputs).squeeze(-1)
