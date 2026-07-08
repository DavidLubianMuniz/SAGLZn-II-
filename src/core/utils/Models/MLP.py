from torch import nn
from enum import Enum, auto
from core.enums.Normalization import Normalization
from core.utils.Utilities import resolve_hidden_dims
from core.utils.Models.Normalization import build_normalization

class MLP(nn.Module):
    class NormMode(Enum):
        NONE = auto()
        BATCH = auto()
        LAYER = auto()

    def __init__(
            self, 
            input_dim, 
            hidden_dims, 
            output_dim, 
            dropout_rate  = 0.0, 
            activation_fn = nn.ReLU, 
            norm_mode     = NormMode.LAYER,
            normalization = None,
            initializer   = nn.init.kaiming_uniform_,
            eps           = 1e-6
        ):

        super().__init__()

        if isinstance(hidden_dims, int):
            hidden_dims = resolve_hidden_dims(input_dim, output_dim, hidden_dims)

        selected_norm = normalization if normalization is not None else norm_mode
        if selected_norm == MLP.NormMode.NONE:
            selected_norm = Normalization.NONE
        elif selected_norm == MLP.NormMode.BATCH:
            selected_norm = Normalization.BATCH
        elif selected_norm == MLP.NormMode.LAYER:
            selected_norm = Normalization.LAYER

        layers   = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            linear = nn.Linear(prev_dim, hidden_dim)

            initializer(linear.weight)
            if linear.bias is not None:
                nn.init.zeros_(linear.bias)
            layers.append(linear)

            norm = build_normalization(selected_norm, hidden_dim, eps=eps, dims=1)
            if not isinstance(norm, nn.Identity):
                layers.append(norm)

            layers.append(activation_fn())

            if dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))

            prev_dim = hidden_dim

        out = nn.Linear(prev_dim, output_dim)

        initializer(out.weight)
        if out.bias is not None:
            nn.init.zeros_(out.bias)
            
        layers.append(out)

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)
