import torch
import torch.nn as nn


class OneHotEncoding(nn.Module):
    def __init__(self, num_categories):
        super().__init__()
        self.num_categories = num_categories

    def forward(self, x):
        return torch.nn.functional.one_hot(x, num_classes=self.num_categories).float()


class EmbeddingLayer(nn.Module):
    """
    Embedding layer that maps encoded numerical features (via linear layers without bias)
    and categorical features (via distinct token vocabularies) into d_model-dimensional tokens.
    """

    def __init__(
        self,
        num_feature_info,
        cat_feature_info,
        d_model,
        embedding_activation=nn.Identity(),
        layer_norm_after_embedding=False,
        use_cls=False,
        cls_position=0,
        cat_encoding="int",
        feature_order="num_cat",
    ):
        super().__init__()
        self.d_model = d_model
        self.embedding_activation = embedding_activation
        self.layer_norm_after_embedding = layer_norm_after_embedding
        self.use_cls = use_cls
        self.cls_position = cls_position
        self.feature_order = feature_order

        self.num_embeddings = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(input_shape, d_model, bias=False),
                    self.embedding_activation,
                )
                for _, input_shape in num_feature_info.items()
            ]
        )

        self.cat_embeddings = nn.ModuleList()
        for _, num_categories in cat_feature_info.items():
            if cat_encoding == "int":
                self.cat_embeddings.append(
                    nn.Sequential(
                        nn.Embedding(num_categories + 1, d_model),
                        self.embedding_activation,
                    )
                )
            elif cat_encoding == "one-hot":
                self.cat_embeddings.append(
                    nn.Sequential(
                        OneHotEncoding(num_categories),
                        nn.Linear(num_categories, d_model, bias=False),
                        self.embedding_activation,
                    )
                )
            else:
                raise ValueError(f"Unsupported cat_encoding: {cat_encoding}")

        if self.use_cls:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        if layer_norm_after_embedding:
            self.embedding_norm = nn.LayerNorm(d_model)

        self.seq_len = len(self.num_embeddings) + len(self.cat_embeddings)

    def forward(self, num_features=None, cat_features=None):
        if self.use_cls:
            batch_size = (
                cat_features[0].size(0)
                if cat_features is not None and len(cat_features) > 0
                else num_features[0].size(0)
            )
            cls_tokens = self.cls_token.expand(batch_size, -1, -1)

        if self.cat_embeddings and cat_features is not None and len(cat_features) > 0:
            cat_embeddings = [
                emb(cat_features[i]) for i, emb in enumerate(self.cat_embeddings)
            ]
            cat_embeddings = torch.stack(cat_embeddings, dim=1)
            if cat_embeddings.dim() == 4 and cat_embeddings.size(2) == 1:
                cat_embeddings = cat_embeddings.squeeze(dim=2)
            if self.layer_norm_after_embedding:
                cat_embeddings = self.embedding_norm(cat_embeddings)
        else:
            cat_embeddings = None

        if self.num_embeddings and num_features is not None and len(num_features) > 0:
            num_embeddings = [
                emb(num_features[i]) for i, emb in enumerate(self.num_embeddings)
            ]
            num_embeddings = torch.stack(num_embeddings, dim=1)
            if self.layer_norm_after_embedding:
                num_embeddings = self.embedding_norm(num_embeddings)
        else:
            num_embeddings = None

        if cat_embeddings is not None and num_embeddings is not None:
            # Paper Section 3 (page 6) & Table 4 (page 8): default is Num|Cat
            if self.feature_order == "num_cat":
                x = torch.cat([num_embeddings, cat_embeddings], dim=1)
            elif self.feature_order == "cat_num":
                x = torch.cat([cat_embeddings, num_embeddings], dim=1)
            else:
                raise ValueError(f"Invalid feature_order: {self.feature_order}")
        elif num_embeddings is not None:
            x = num_embeddings
        elif cat_embeddings is not None:
            x = cat_embeddings
        else:
            raise ValueError("No features provided to the model.")

        if self.use_cls:
            if self.cls_position == 0:
                x = torch.cat([cls_tokens, x], dim=1)
            elif self.cls_position in (1, -1):
                x = torch.cat([x, cls_tokens], dim=1)
            else:
                raise ValueError("Invalid cls_position value. Expected 0, 1, or -1.")

        return x
