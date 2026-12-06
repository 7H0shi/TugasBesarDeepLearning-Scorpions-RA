import torch
import torch.nn as nn


class ResidualGatedAttentionPooling(nn.Module):
    """
    Residual Gated Attention Pooling (RGAP) -- Experiment 2.

    Replaces the baseline average pooling over the J feature tokens produced by
    the Mamba stack. Given tokens ``H = [h_1, ..., h_J]`` with shape
    ``(B, J, d_model)``:

        ĥ_j = LayerNorm(h_j)                       (scoring branch only)
        s_j = wᵀ ( tanh(V ĥ_j) ⊙ sigmoid(U ĥ_j) )  gated attention score
        a   = softmax_j(s)                         a_j >= 0, sum_j a_j = 1
        z   = sum_j a_j * h_j                      attention-pooled vector
        out = mean_j(h_j) + g ⊙ z                  residual path + channel gate

    * "Gated"    -> the tanh * sigmoid gated scoring of Ilse et al. (2018).
    * "Residual" -> the skip path through the baseline mean pooling, scaled by
                    a learnable per-channel gate ``g`` on the attention branch.

    Initialisation is chosen so that the layer starts as the baseline:
    ``w = 0`` gives exactly uniform attention (``z == mean``), and ``g = 1``
    gives ``out == 2 * mean``. The 2x factor is removed by the RMSNorm
    (``norm_f``) that follows pooling in ``Mambular.forward``, so training
    starts from (numerically) the same function as average pooling and the
    attention weights ``a`` can then move away from uniform.

    The attention weights ``a`` (B, J) are returned together with the pooled
    vector so they can be used as per-feature importance scores.

    Extra parameters: ``3*d_model + 2*attn_dim*(d_model + 1) + attn_dim``
    (4,384 for d_model=64, attn_dim=32, i.e. ~1.3% of the 331k baseline).
    """

    def __init__(self, d_model: int, attn_dim: int | None = None):
        super().__init__()
        if attn_dim is None:
            attn_dim = max(d_model // 2, 1)
        self.d_model = d_model
        self.attn_dim = attn_dim

        self.score_norm = nn.LayerNorm(d_model)
        self.proj_v = nn.Linear(d_model, attn_dim)  # tanh branch
        self.proj_u = nn.Linear(d_model, attn_dim)  # sigmoid (gate) branch
        self.score = nn.Linear(attn_dim, 1, bias=False)
        self.res_gate = nn.Parameter(torch.ones(d_model))

        # w = 0  ->  uniform attention at initialisation (== average pooling)
        nn.init.zeros_(self.score.weight)

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: Mamba output tokens, shape (B, J, d_model).
        Returns:
            pooled: (B, d_model)
            attn:   (B, J) attention weights over the J feature tokens.
        """
        h = self.score_norm(x)
        gated = torch.tanh(self.proj_v(h)) * torch.sigmoid(self.proj_u(h))
        attn = torch.softmax(self.score(gated).squeeze(-1), dim=1)
        attn_pooled = torch.einsum("bj,bjd->bd", attn, x)
        pooled = x.mean(dim=1) + self.res_gate * attn_pooled
        return pooled, attn
