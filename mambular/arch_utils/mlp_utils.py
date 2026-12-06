import torch.nn as nn


class Linear_skip_block(nn.Module):
    """Linear block with activation, dropout, optional BatchNorm and skip connection."""

    def __init__(
        self,
        n_input,
        n_output,
        dropout_rate,
        activation_fn=nn.LeakyReLU(),
        use_batch_norm=False,
    ):
        super().__init__()
        self.fc = nn.Linear(n_input, n_output)
        self.act = activation_fn
        self.drop = nn.Dropout(dropout_rate)
        self.use_batch_norm = use_batch_norm
        self.use_skip = n_input == n_output
        if use_batch_norm:
            self.batch_norm = nn.BatchNorm1d(n_output)

    def forward(self, x):
        x0 = x
        x = self.fc(x)
        x = self.act(x)
        if self.use_batch_norm:
            x = self.batch_norm(x)
        if self.use_skip:
            x = x + x0
        return self.drop(x)


class Linear_block(nn.Module):
    """Linear block with activation, dropout, and optional BatchNorm."""

    def __init__(
        self,
        n_input,
        n_output,
        dropout_rate,
        activation_fn=nn.LeakyReLU(),
        batch_norm=False,
    ):
        super().__init__()
        modules = [
            nn.Linear(n_input, n_output),
            activation_fn,
            nn.Dropout(dropout_rate),
        ]
        if batch_norm:
            modules.append(nn.BatchNorm1d(n_output))
        self.block = nn.Sequential(*modules)

    def forward(self, x):
        return self.block(x)


class MLP(nn.Module):
    """Multi-layer perceptron head for tabular tasks. When hidden_units_list is empty,
    acts as a single linear output layer (paper Section 3, page 6)."""

    def __init__(
        self,
        n_input_units,
        hidden_units_list=(),
        n_output_units: int = 1,
        dropout_rate: float = 0.1,
        use_skip_layers: bool = False,
        activation_fn=nn.LeakyReLU(),
        use_batch_norm: bool = False,
    ):
        super().__init__()
        self.n_input_units = n_input_units
        self.hidden_units_list = hidden_units_list
        self.dropout_rate = dropout_rate
        self.n_output_units = n_output_units

        layers = []
        input_units = n_input_units
        for n_hidden_units in hidden_units_list:
            if use_skip_layers and input_units == n_hidden_units:
                layers.append(
                    Linear_skip_block(
                        input_units,
                        n_hidden_units,
                        dropout_rate,
                        activation_fn,
                        use_batch_norm,
                    )
                )
            else:
                layers.append(
                    Linear_block(
                        input_units,
                        n_hidden_units,
                        dropout_rate,
                        activation_fn,
                        use_batch_norm,
                    )
                )
            input_units = n_hidden_units

        self.hidden_layers = nn.Sequential(*layers)
        self.linear_final = nn.Linear(input_units, n_output_units)

    def forward(self, x):
        x = self.hidden_layers(x)
        return self.linear_final(x)
