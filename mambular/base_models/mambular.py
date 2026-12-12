import torch
from ..arch_utils.crossnet import CrossNet
from ..arch_utils.embedding_layer import EmbeddingLayer
from ..arch_utils.mamba_arch import Mamba
from ..arch_utils.mlp_utils import MLP
from ..arch_utils.pooling_layers import ResidualGatedAttentionPooling
from ..arch_utils.normalization_layers import (
    BatchNorm,
    GroupNorm,
    InstanceNorm,
    LayerNorm,
    LearnableLayerScaling,
    RMSNorm,
)
from ..configs.mambular_config import DefaultMambularConfig
from .basemodel import BaseModel


NORM_MAP = {
    "RMSNorm": RMSNorm,
    "LayerNorm": LayerNorm,
    "BatchNorm": BatchNorm,
    "InstanceNorm": InstanceNorm,
    "GroupNorm": GroupNorm,
    "LearnableLayerScaling": LearnableLayerScaling,
}


def _build_norm(norm_name: str, norm_cls, dim: int, eps: float):
    if norm_name == "GroupNorm":
        return GroupNorm(1, dim, eps=eps)
    if norm_name == "LearnableLayerScaling":
        return LearnableLayerScaling(dim)
    return norm_cls(dim, eps=eps)


class Mambular(BaseModel):
    """
    Exact PyTorch Mambular model from basf/mamba-tabular (v0.2.4) configured for
    the paper's tabular benchmarks.
    """

    def __init__(
        self,
        cat_feature_info,
        num_feature_info,
        num_classes=1,
        config: DefaultMambularConfig = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if config is None:
            config = DefaultMambularConfig()
        self.save_hyperparameters(ignore=["cat_feature_info", "num_feature_info"])

        self.lr = self.hparams.get("lr", config.lr)
        self.lr_patience = self.hparams.get("lr_patience", config.lr_patience)
        self.weight_decay = self.hparams.get("weight_decay", config.weight_decay)
        self.lr_factor = self.hparams.get("lr_factor", config.lr_factor)
        self.pooling_method = self.hparams.get("pooling_method", config.pooling_method)
        self.shuffle_embeddings = self.hparams.get(
            "shuffle_embeddings", config.shuffle_embeddings
        )
        self.cat_feature_info = cat_feature_info
        self.num_feature_info = num_feature_info

        d_model = self.hparams.get("d_model", config.d_model)
        norm_name = self.hparams.get("norm", config.norm)
        if norm_name not in NORM_MAP:
            raise ValueError(f"Unsupported normalization layer: {norm_name}")
        norm_cls = NORM_MAP[norm_name]
        layer_norm_eps = self.hparams.get("layer_norm_eps", config.layer_norm_eps)

        # Exp 3: K = J. J = number of feature tokens (+1 if a [CLS] token is appended).
        use_cls = self.pooling_method == "cls" or self.hparams.get(
            "use_cls", config.use_cls
        )
        self.use_cls = use_cls
        seq_len = len(num_feature_info) + len(cat_feature_info) + int(use_cls)
        if self.hparams.get("full_sequence_kernel", config.full_sequence_kernel):
            d_conv = seq_len
        else:
            d_conv = self.hparams.get("d_conv", config.d_conv)

        self.use_crossnet = self.hparams.get(
            "use_crossnet", getattr(config, "use_crossnet", False)
        )
        use_learnable_interaction = (
            False
            if self.use_crossnet
            else self.hparams.get(
                "use_learnable_interaction", config.use_learnable_interaction
            )
        )

        self.mamba = Mamba(
            d_model=d_model,
            n_layers=self.hparams.get("n_layers", config.n_layers),
            expand_factor=self.hparams.get("expand_factor", config.expand_factor),
            bias=self.hparams.get("bias", config.bias),
            d_conv=d_conv,
            conv_bias=self.hparams.get("conv_bias", config.conv_bias),
            dropout=self.hparams.get("dropout", config.dropout),
            dt_rank=self.hparams.get("dt_rank", config.dt_rank),
            d_state=self.hparams.get("d_state", config.d_state),
            dt_scale=self.hparams.get("dt_scale", config.dt_scale),
            dt_init=self.hparams.get("dt_init", config.dt_init),
            dt_max=self.hparams.get("dt_max", config.dt_max),
            dt_min=self.hparams.get("dt_min", config.dt_min),
            dt_init_floor=self.hparams.get("dt_init_floor", config.dt_init_floor),
            norm=norm_cls,
            activation=self.hparams.get("activation", config.activation),
            bidirectional=self.hparams.get("bidirectional", config.bidirectional),
            share_bidirectional_weights=self.hparams.get(
                "share_bidirectional_weights", config.share_bidirectional_weights
            ),
            use_learnable_interaction=use_learnable_interaction,
            AD_weight_decay=self.hparams.get(
                "AD_weight_decay", config.AD_weight_decay
            ),
            BC_layer_norm=self.hparams.get("BC_layer_norm", config.BC_layer_norm),
            layer_norm_eps=layer_norm_eps,
        )

        self.norm_f = _build_norm(norm_name, norm_cls, d_model, layer_norm_eps)

        self.embedding_layer = EmbeddingLayer(
            num_feature_info=num_feature_info,
            cat_feature_info=cat_feature_info,
            d_model=d_model,
            embedding_activation=self.hparams.get(
                "embedding_activation", config.embedding_activation
            ),
            layer_norm_after_embedding=self.hparams.get(
                "layer_norm_after_embedding", config.layer_norm_after_embedding
            ),
            use_cls=use_cls,
            cls_position=-1,
            cat_encoding=self.hparams.get("cat_encoding", config.cat_encoding),
            feature_order=self.hparams.get("feature_order", config.feature_order),
            numerical_embedding_type=self.hparams.get(
                "numerical_embedding_type",
                getattr(config, "numerical_embedding_type", "linear"),
            ),
            plr_n_frequencies=self.hparams.get(
                "plr_n_frequencies",
                getattr(config, "plr_n_frequencies", 32),
            ),
            plr_sigma=self.hparams.get(
                "plr_sigma",
                getattr(config, "plr_sigma", 0.1),
            ),
        )

        n_tokens = self.embedding_layer.seq_len + (1 if use_cls else 0)
        cross_input_dim = n_tokens * d_model
        head_input_dim = d_model + cross_input_dim if self.use_crossnet else d_model

        self.tabular_head = MLP(
            head_input_dim,
            hidden_units_list=self.hparams.get(
                "head_layer_sizes", config.head_layer_sizes
            ),
            dropout_rate=self.hparams.get("head_dropout", config.head_dropout),
            use_skip_layers=self.hparams.get(
                "head_skip_layers", config.head_skip_layers
            ),
            activation_fn=self.hparams.get("head_activation", config.head_activation),
            use_batch_norm=self.hparams.get(
                "head_use_batch_norm", config.head_use_batch_norm
            ),
            n_output_units=num_classes,
        )

        if self.shuffle_embeddings:
            self.register_buffer("perm", torch.randperm(self.embedding_layer.seq_len))

        # Experiment 2: Residual Gated Attention Pooling. Created last on purpose so
        # the random init of every baseline module is unchanged vs. pooling="avg".
        if self.pooling_method == "rgap":
            self.pool = ResidualGatedAttentionPooling(
                d_model,
                attn_dim=self.hparams.get(
                    "pooling_attn_dim", getattr(config, "pooling_attn_dim", None)
                ),
            )

        # Experiment 4: Parallel CrossNet (DCN-v2) for explicit multiplicative
        # non-linear feature interactions replacing simple linear interaction (zW).
        if self.use_crossnet:
            self.crossnet = CrossNet(
                input_dim=cross_input_dim,
                num_layers=self.hparams.get(
                    "crossnet_layers", getattr(config, "crossnet_layers", 2)
                ),
                low_rank=self.hparams.get(
                    "crossnet_low_rank", getattr(config, "crossnet_low_rank", 32)
                ),
                dropout=self.hparams.get(
                    "crossnet_dropout", getattr(config, "crossnet_dropout", 0.0)
                ),
            )
            self.cross_norm = _build_norm(
                norm_name, norm_cls, cross_input_dim, layer_norm_eps
            )

    def forward(self, num_features, cat_features, return_attention=False):
        if return_attention and self.pooling_method != "rgap":
            raise ValueError("return_attention=True requires pooling_method='rgap'")

        x_emb = self.embedding_layer(num_features, cat_features)

        if self.shuffle_embeddings:
            x = x_emb[:, self.perm, :]
        else:
            x = x_emb

        x = self.mamba(x)

        attn = None
        if self.pooling_method == "avg":
            x = torch.mean(x, dim=1)
        elif self.pooling_method == "max":
            x, _ = torch.max(x, dim=1)
        elif self.pooling_method == "sum":
            x = torch.sum(x, dim=1)
        elif self.pooling_method == "rgap":
            x, attn = self.pool(x)
            if self.shuffle_embeddings:
                # map weights from shuffled token positions back to feature order
                attn = attn[:, torch.argsort(self.perm)]
        elif self.pooling_method in ("cls", "cls_token", "last"):
            x = x[:, -1]
        else:
            raise ValueError(f"Invalid pooling method: {self.pooling_method}")

        x = self.norm_f(x)
        if self.use_crossnet:
            x_cross = self.crossnet(x_emb.reshape(x_emb.size(0), -1))
            x_cross = self.cross_norm(x_cross)
            x = torch.cat([x, x_cross], dim=-1)

        out = self.tabular_head(x)
        if return_attention:
            return out, attn
        return out
