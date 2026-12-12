from dataclasses import dataclass, field
from typing import Callable, Optional, Tuple
import torch.nn as nn


@dataclass
class DefaultMambularConfig:
    """
    Configuration class for the Default Mambular model matching the paper
    (Table 14, page 18 & Table 22, page 21) and basf/mamba-tabular v0.2.4.
    """

    lr: float = 1e-04
    lr_patience: int = 10
    weight_decay: float = 1e-06
    lr_factor: float = 0.1
    d_model: int = 64
    n_layers: int = 4
    expand_factor: int = 2
    bias: bool = False
    d_conv: int = 4
    conv_bias: bool = True
    dropout: float = 0.0
    dt_rank: str = "auto"
    d_state: int = 128
    dt_scale: float = 1.0
    dt_init: str = "random"
    dt_max: float = 0.1
    dt_min: float = 1e-04
    dt_init_floor: float = 1e-04
    norm: str = "RMSNorm"
    activation: Callable = field(default_factory=nn.SiLU)
    embedding_activation: Callable = field(default_factory=nn.Identity)
    head_layer_sizes: Tuple[int, ...] = ()
    head_dropout: float = 0.5
    head_skip_layers: bool = False
    head_activation: Callable = field(default_factory=nn.SELU)
    head_use_batch_norm: bool = False
    layer_norm_after_embedding: bool = False
    pooling_method: str = "avg"
    pooling_attn_dim: Optional[int] = None
    bidirectional: bool = False
    # Exp 3: reuse ONE SSM parameter set for the forward and reversed pass
    share_bidirectional_weights: bool = False
    # Exp 3: conv1d kernel K = J (number of feature tokens) instead of d_conv
    full_sequence_kernel: bool = False
    use_learnable_interaction: bool = False
    use_cls: bool = False
    shuffle_embeddings: bool = False
    layer_norm_eps: float = 1e-05
    AD_weight_decay: bool = True
    BC_layer_norm: bool = False
    cat_encoding: str = "int"
    feature_order: str = "num_cat"
    numerical_embedding_type: str = "linear"
    plr_n_frequencies: int = 32
    plr_sigma: float = 0.1
    use_crossnet: bool = False
    crossnet_layers: int = 2
    crossnet_low_rank: Optional[int] = 32
    crossnet_dropout: float = 0.0
