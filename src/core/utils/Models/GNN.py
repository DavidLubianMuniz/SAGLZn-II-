import torch_geometric.nn as pyg_nn 

from torch import nn
from core.utils.Utilities import resolve_hidden_dims

class GNN(nn.Module):
    def __init__(self, input_dim, hidden_dims, output_dim, activation_function, heads, dropout_rate, add_self_loops, edge_dim, residual):
        super().__init__()

        if isinstance(hidden_dims, int):
            hidden_dims = resolve_hidden_dims(input_dim, output_dim, hidden_dims)

        layers   = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims + [output_dim]:
            conv   = pyg_nn.GATv2Conv(
                prev_dim, 
                hidden_dim, 
                heads          = heads,
                dropout        = dropout_rate, 
                concat         = False,
                add_self_loops = add_self_loops,
                edge_dim       = edge_dim,
                residual       = residual
            )

            layers.append(conv)

            if activation_function is not None:
                layers.append(activation_function())

            if dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))

            prev_dim = hidden_dim

        out = pyg_nn.GATv2Conv(
            prev_dim, 
            output_dim, 
            heads          = heads,
            dropout        = dropout_rate, 
            concat         = False,
            add_self_loops = add_self_loops,
            residual       = residual
        )

        layers.append(out)

        self.network = nn.Sequential(*layers)   

    def forward(self, x):
        return self.network(x)