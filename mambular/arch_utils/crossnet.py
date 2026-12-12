from typing import Optional
import torch
import torch.nn as nn


class CrossLayerV2(nn.Module):
    """
    Single DCN-v2 Cross Layer (Wang et al., WWW 2021).

    Computes explicit multiplicative non-linear feature interactions:
        x_{l+1} = x_0 * (W_l x_l + b_l) + x_l

    When ``low_rank`` is specified, factorizes ``W_l = U_l V_l^T`` (Eq. 2 of
    DCN-v2) so each layer uses ``2 * D * r + D`` parameters instead of
    ``D^2 + D``:
        x_{l+1} = x_0 * (U_l (V_l^T x_l) + b_l) + x_l
    """

    def __init__(self, input_dim: int, low_rank: Optional[int] = None):
        super().__init__()
        self.input_dim = input_dim
        self.low_rank = low_rank

        if low_rank is not None and low_rank > 0:
            self.u_proj = nn.Linear(low_rank, input_dim, bias=False)
            self.v_proj = nn.Linear(input_dim, low_rank, bias=False)
            nn.init.xavier_uniform_(self.u_proj.weight)
            nn.init.xavier_uniform_(self.v_proj.weight)
        else:
            self.weight = nn.Linear(input_dim, input_dim, bias=False)
            nn.init.xavier_uniform_(self.weight.weight)

        self.bias = nn.Parameter(torch.zeros(input_dim))

    def forward(self, x0: torch.Tensor, xl: torch.Tensor) -> torch.Tensor:
        if self.low_rank is not None and self.low_rank > 0:
            crossed = self.u_proj(self.v_proj(xl)) + self.bias
        else:
            crossed = self.weight(xl) + self.bias
        return x0 * crossed + xl


class CrossNet(nn.Module):
    """
    Stacked DCN-v2 Cross Network -- Experiment 4.

    Accepts flattened feature embeddings ``x0`` of shape ``(B, J * d_model)``
    and applies ``num_layers`` cross layers to produce explicit bounded-degree
    multiplicative feature interactions up to order ``num_layers + 1``,
    replacing simple linear interaction (``zW``).
    """

    def __init__(
        self,
        input_dim: int,
        num_layers: int = 2,
        low_rank: Optional[int] = 32,
        dropout: float = 0.0,
    ):
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        self.input_dim = input_dim
        self.num_layers = num_layers
        self.low_rank = low_rank
        self.layers = nn.ModuleList(
            [CrossLayerV2(input_dim, low_rank=low_rank) for _ in range(num_layers)]
        )
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        xl = x0
        for layer in self.layers:
            xl = self.dropout(layer(x0, xl))
        return xl

