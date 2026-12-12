import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .normalization_layers import (
    BatchNorm,
    GroupNorm,
    InstanceNorm,
    LayerNorm,
    LearnableLayerScaling,
    RMSNorm,
)


### Heavily inspired and mostly taken from https://github.com/alxndrTL/mamba.py
### and basf/mamba-tabular (v0.2.4)


class Mamba(nn.Module):
    """Mamba model composed of multiple ResidualBlocks."""

    def __init__(
        self,
        d_model=32,
        n_layers=8,
        expand_factor=2,
        bias=False,
        d_conv=8,
        conv_bias=True,
        dropout=0.01,
        dt_rank="auto",
        d_state=16,
        dt_scale=1.0,
        dt_init="random",
        dt_max=0.1,
        dt_min=1e-03,
        dt_init_floor=1e-04,
        norm=RMSNorm,
        activation=F.silu,
        bidirectional=False,
        share_bidirectional_weights=False,
        use_learnable_interaction=False,
        layer_norm_eps=1e-05,
        AD_weight_decay=False,
        BC_layer_norm=True,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                ResidualBlock(
                    d_model=d_model,
                    expand_factor=expand_factor,
                    bias=bias,
                    d_conv=d_conv,
                    conv_bias=conv_bias,
                    dropout=dropout,
                    dt_rank=dt_rank,
                    d_state=d_state,
                    dt_scale=dt_scale,
                    dt_init=dt_init,
                    dt_max=dt_max,
                    dt_min=dt_min,
                    dt_init_floor=dt_init_floor,
                    norm=norm,
                    activation=activation,
                    bidirectional=bidirectional,
                    share_bidirectional_weights=share_bidirectional_weights,
                    use_learnable_interaction=use_learnable_interaction,
                    layer_norm_eps=layer_norm_eps,
                    AD_weight_decay=AD_weight_decay,
                    BC_layer_norm=BC_layer_norm,
                )
                for _ in range(n_layers)
            ]
        )

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class ResidualBlock(nn.Module):
    """Residual block composed of a MambaBlock and a normalization layer."""

    VALID_NORMALIZATION_LAYERS = {
        "RMSNorm": RMSNorm,
        "LayerNorm": LayerNorm,
        "LearnableLayerScaling": LearnableLayerScaling,
        "BatchNorm": BatchNorm,
        "InstanceNorm": InstanceNorm,
        "GroupNorm": GroupNorm,
    }

    def __init__(
        self,
        d_model=32,
        expand_factor=2,
        bias=False,
        d_conv=16,
        conv_bias=True,
        dropout=0.01,
        dt_rank="auto",
        d_state=32,
        dt_scale=1.0,
        dt_init="random",
        dt_max=0.1,
        dt_min=1e-03,
        dt_init_floor=1e-04,
        norm=RMSNorm,
        activation=F.silu,
        bidirectional=False,
        share_bidirectional_weights=False,
        use_learnable_interaction=False,
        layer_norm_eps=1e-05,
        AD_weight_decay=False,
        BC_layer_norm=False,
    ):
        super().__init__()

        if isinstance(norm, type) and norm.__name__ not in self.VALID_NORMALIZATION_LAYERS:
            raise ValueError(
                f"Invalid normalization layer: {norm.__name__}. "
                f"Valid options are: {', '.join(self.VALID_NORMALIZATION_LAYERS.keys())}"
            )
        elif isinstance(norm, str):
            if norm not in self.VALID_NORMALIZATION_LAYERS:
                raise ValueError(
                    f"Invalid normalization layer: {norm}. "
                    f"Valid options are: {', '.join(self.VALID_NORMALIZATION_LAYERS.keys())}"
                )
            norm = self.VALID_NORMALIZATION_LAYERS[norm]

        if dt_rank == "auto":
            dt_rank = math.ceil(d_model / 16)

        self.layers = MambaBlock(
            d_model=d_model,
            expand_factor=expand_factor,
            bias=bias,
            d_conv=d_conv,
            conv_bias=conv_bias,
            dropout=dropout,
            dt_rank=dt_rank,
            d_state=d_state,
            dt_scale=dt_scale,
            dt_init=dt_init,
            dt_max=dt_max,
            dt_min=dt_min,
            dt_init_floor=dt_init_floor,
            activation=activation,
            bidirectional=bidirectional,
            share_bidirectional_weights=share_bidirectional_weights,
            use_learnable_interaction=use_learnable_interaction,
            layer_norm_eps=layer_norm_eps,
            AD_weight_decay=AD_weight_decay,
            BC_layer_norm=BC_layer_norm,
        )
        self.norm = norm(d_model, eps=layer_norm_eps)

    def forward(self, x):
        return self.layers(self.norm(x)) + x


class MambaBlock(nn.Module):
    """MambaBlock module containing the 1D convolution and selective SSM scan."""

    def __init__(
        self,
        d_model=32,
        expand_factor=2,
        bias=False,
        d_conv=16,
        conv_bias=True,
        dropout=0.01,
        dt_rank="auto",
        d_state=32,
        dt_scale=1.0,
        dt_init="random",
        dt_max=0.1,
        dt_min=1e-03,
        dt_init_floor=1e-04,
        activation=F.silu,
        bidirectional=False,
        share_bidirectional_weights=False,
        use_learnable_interaction=False,
        layer_norm_eps=1e-05,
        AD_weight_decay=False,
        BC_layer_norm=False,
    ):
        super().__init__()
        if dt_rank == "auto":
            dt_rank = math.ceil(d_model / 16)
        self.d_inner = d_model * expand_factor
        self.bidirectional = bidirectional
        # Exp 3: one SSM parameter set reused for the forward and the reversed pass.
        self.share_bidirectional_weights = bidirectional and share_bidirectional_weights
        # separate (paper-style) backward parameters exist only when not shared
        self.separate_bwd = bidirectional and not share_bidirectional_weights
        self.use_learnable_interaction = use_learnable_interaction

        self.in_proj_fwd = nn.Linear(d_model, 2 * self.d_inner, bias=bias)
        if self.separate_bwd:
            self.in_proj_bwd = nn.Linear(d_model, 2 * self.d_inner, bias=bias)

        self.conv1d_fwd = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            bias=conv_bias,
            groups=self.d_inner,
            padding=d_conv - 1,
        )
        if self.separate_bwd:
            self.conv1d_bwd = nn.Conv1d(
                in_channels=self.d_inner,
                out_channels=self.d_inner,
                kernel_size=d_conv,
                bias=conv_bias,
                groups=self.d_inner,
                padding=d_conv - 1,
            )

        self.dropout = nn.Dropout(dropout)
        self.activation = activation

        if self.use_learnable_interaction:
            self.learnable_interaction = LearnableFeatureInteraction(self.d_inner)

        self.x_proj_fwd = nn.Linear(self.d_inner, dt_rank + 2 * d_state, bias=False)
        if self.separate_bwd:
            self.x_proj_bwd = nn.Linear(self.d_inner, dt_rank + 2 * d_state, bias=False)

        self.dt_proj_fwd = nn.Linear(dt_rank, self.d_inner, bias=True)
        if self.separate_bwd:
            self.dt_proj_bwd = nn.Linear(dt_rank, self.d_inner, bias=True)

        dt_init_std = dt_rank**-0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(self.dt_proj_fwd.weight, dt_init_std)
            if self.separate_bwd:
                nn.init.constant_(self.dt_proj_bwd.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(self.dt_proj_fwd.weight, -dt_init_std, dt_init_std)
            if self.separate_bwd:
                nn.init.uniform_(self.dt_proj_bwd.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError(f"Unsupported dt_init: {dt_init}")

        dt_fwd = torch.exp(
            torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt_fwd = dt_fwd + torch.log(-torch.expm1(-dt_fwd))
        with torch.no_grad():
            self.dt_proj_fwd.bias.copy_(inv_dt_fwd)

        if self.separate_bwd:
            dt_bwd = torch.exp(
                torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min))
                + math.log(dt_min)
            ).clamp(min=dt_init_floor)
            inv_dt_bwd = dt_bwd + torch.log(-torch.expm1(-dt_bwd))
            with torch.no_grad():
                self.dt_proj_bwd.bias.copy_(inv_dt_bwd)

        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log_fwd = nn.Parameter(torch.log(A))
        self.D_fwd = nn.Parameter(torch.ones(self.d_inner))

        if self.separate_bwd:
            self.A_log_bwd = nn.Parameter(torch.log(A))
            self.D_bwd = nn.Parameter(torch.ones(self.d_inner))

        if not AD_weight_decay:
            self.A_log_fwd._no_weight_decay = True
            self.D_fwd._no_weight_decay = True
            if self.separate_bwd:
                self.A_log_bwd._no_weight_decay = True
                self.D_bwd._no_weight_decay = True

        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)
        self.dt_rank = dt_rank
        self.d_state = d_state

        if BC_layer_norm:
            self.dt_layernorm = RMSNorm(self.dt_rank, eps=layer_norm_eps)
            self.B_layernorm = RMSNorm(self.d_state, eps=layer_norm_eps)
            self.C_layernorm = RMSNorm(self.d_state, eps=layer_norm_eps)
        else:
            self.dt_layernorm = None
            self.B_layernorm = None
            self.C_layernorm = None

    def _conv_act_ssm(self, x_in):
        """conv1d -> (interaction) -> activation -> dropout -> SSM, on one direction.

        Uses ONLY the forward parameter set (conv1d_fwd, x_proj_fwd, dt_proj_fwd,
        A_log_fwd, D_fwd). The shared bidirectional mode calls it twice, so the
        reversed pass reuses exactly the same weights.
        """
        L = x_in.shape[1]
        h = x_in.transpose(1, 2)
        h = self.conv1d_fwd(h)[:, :, :L]  # causal conv (padding = K - 1, cut to L)
        h = h.transpose(1, 2)
        if self.use_learnable_interaction:
            h = self.learnable_interaction(h)
        h = self.activation(h)
        h = self.dropout(h)
        return self.ssm(h, forward=True)

    def _forward_shared_bidirectional(self, x):
        """Experiment 3: weight-shared bidirectional pass.

        The sequence is reversed BEFORE the conv, so in the backward pass both the
        conv (kernel K=J) and the SSM scan look at the "future" features. Because
        every parameter is reused and in_proj / out_proj / gating are position-wise,
        the block is flip-equivariant: block(flip(x)) == flip(block(x)).
        """
        xz = self.in_proj_fwd(x)
        x_in, z = xz.chunk(2, dim=-1)

        y_fwd = self._conv_act_ssm(x_in)
        y_bwd = self._conv_act_ssm(torch.flip(x_in, [1]))
        y = y_fwd + torch.flip(y_bwd, [1])  # sum, same merge as the paper-style bi

        z = self.activation(z)
        z = self.dropout(z)
        return self.out_proj(y * z)

    def forward(self, x):
        if self.share_bidirectional_weights:
            return self._forward_shared_bidirectional(x)

        _, L, _ = x.shape

        xz_fwd = self.in_proj_fwd(x)
        x_fwd, z_fwd = xz_fwd.chunk(2, dim=-1)

        x_fwd = x_fwd.transpose(1, 2)
        x_fwd = self.conv1d_fwd(x_fwd)[:, :, :L]
        x_fwd = x_fwd.transpose(1, 2)

        if self.bidirectional:
            xz_bwd = self.in_proj_bwd(x)
            x_bwd, _ = xz_bwd.chunk(2, dim=-1)

            x_bwd = x_bwd.transpose(1, 2)
            x_bwd = self.conv1d_bwd(x_bwd)[:, :, :L]
            x_bwd = x_bwd.transpose(1, 2)

        if self.use_learnable_interaction:
            x_fwd = self.learnable_interaction(x_fwd)
            if self.bidirectional:
                x_bwd = self.learnable_interaction(x_bwd)

        x_fwd = self.activation(x_fwd)
        x_fwd = self.dropout(x_fwd)
        y_fwd = self.ssm(x_fwd, forward=True)

        if self.bidirectional:
            x_bwd = self.activation(x_bwd)
            x_bwd = self.dropout(x_bwd)
            y_bwd = self.ssm(torch.flip(x_bwd, [1]), forward=False)
            y = y_fwd + torch.flip(y_bwd, [1])
        else:
            y = y_fwd

        z_fwd = self.activation(z_fwd)
        z_fwd = self.dropout(z_fwd)

        output = y * z_fwd
        return self.out_proj(output)

    def _apply_layernorms(self, dt, B, C):
        if self.dt_layernorm is not None:
            dt = self.dt_layernorm(dt)
        if self.B_layernorm is not None:
            B = self.B_layernorm(B)
        if self.C_layernorm is not None:
            C = self.C_layernorm(C)
        return dt, B, C

    def ssm(self, x, forward=True):
        if forward:
            A = -torch.exp(self.A_log_fwd.float())
            D = self.D_fwd.float()
            deltaBC = self.x_proj_fwd(x)
            delta, B, C = torch.split(
                deltaBC, [self.dt_rank, self.d_state, self.d_state], dim=-1
            )
            delta, B, C = self._apply_layernorms(delta, B, C)
            delta = F.softplus(self.dt_proj_fwd(delta))
        else:
            A = -torch.exp(self.A_log_bwd.float())
            D = self.D_bwd.float()
            deltaBC = self.x_proj_bwd(x)
            delta, B, C = torch.split(
                deltaBC, [self.dt_rank, self.d_state, self.d_state], dim=-1
            )
            delta, B, C = self._apply_layernorms(delta, B, C)
            delta = F.softplus(self.dt_proj_bwd(delta))

        return self.selective_scan_seq(x, delta, A, B, C, D)

    def selective_scan_seq(self, x, delta, A, B, C, D):
        _, L, _ = x.shape

        deltaA = torch.exp(delta.unsqueeze(-1) * A)
        deltaB = delta.unsqueeze(-1) * B.unsqueeze(2)
        BX = deltaB * x.unsqueeze(-1)

        h = torch.zeros(
            x.size(0), self.d_inner, self.d_state, device=deltaA.device, dtype=deltaA.dtype
        )
        hs = []

        for t in range(L):
            h = deltaA[:, t] * h + BX[:, t]
            hs.append(h)

        hs = torch.stack(hs, dim=1)
        y = (hs @ C.unsqueeze(-1)).squeeze(3)
        return y + D * x


class LearnableFeatureInteraction(nn.Module):
    def __init__(self, n_vars):
        super().__init__()
        self.interaction_weights = nn.Parameter(torch.Tensor(n_vars, n_vars))
        nn.init.xavier_uniform_(self.interaction_weights)

    def forward(self, x):
        batch_size, n_vars, d_model = x.size()
        interactions = torch.matmul(x, self.interaction_weights)
        return interactions.view(batch_size, n_vars, d_model)
