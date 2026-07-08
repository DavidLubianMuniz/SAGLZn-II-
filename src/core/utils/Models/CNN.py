import torch
import torch.nn as nn

from torch.utils.checkpoint import checkpoint
from core.enums.Normalization import Normalization, resolve_normalization
from core.utils.Models.Gaussiankernels import GaussianKernels
from core.utils.Models.Normalization import build_normalization

class CNN(nn.Module):
    def __init__(
        self,
        device: torch.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'),

        n_rhos: int = 3,                     # Number of radial bins (as in MaSIF-site: 3 bins).
        n_thetas: int = 4,                   # Number of angular bins (as in MaSIF-site: 4 bins).
        max_rho: float = 9.0,                # Maximum geodesic radius of the patch (as in MaSIF-site: 9 Å).
        init_sigma_rho: float = 1.5,         # Initial stdev for rho (max_rho / 8 = 1.5).
        init_sigma_theta: float = 1.0,       # Initial stdev for theta.
        n_feats: int = 5,                    # Number of input features (channels[0]).
        eps: float = 1e-5,                   # Epsilon for numerical stability.

        n_conv_layers = 1,                   # Number of convolutional layers ( > 1 use 2D CNN)
        n_conv_filters = 32,                 # Number of filters in convolutional layers (if n_conv_layers > 1).
        conv_kernel_size = 3,                # Kernel size for convolutional layers (if n_conv_layers > 1).

        n_rotations: int = 16,               # Amount of rotations for rotational invariance.
        mean_gauss_activation: bool = False, # Whether to normalize gaussian activations by mean.

        n_mlp_layers: int = 3,               # Number of MLP layers.
        emb_dim: int = 80,                   # Final embedding dimension (hyperparam, tunable; default 80 as in MaSIF hidden).
        separated: bool = False,             # Combine all features into one embedding at the final MLP or use one MLP per feature
        normalization: Normalization | str = Normalization.LAYER,
    ):
        super().__init__()

        self.n_rhos   = n_rhos
        self.n_thetas = n_thetas 
        self.max_rho  = max_rho
        self.n_feats  = n_feats

        self.separated = separated
        
        self.n_gauss = n_thetas * n_rhos  # Total bins (radial x angular).

        self.n_rotations           = n_rotations
        self.mean_gauss_activation = mean_gauss_activation
        self.eps                   = eps
        self.n_mlp_layers          = n_mlp_layers
        self.emb_dim               = emb_dim
        self.device                = device
        self.relu                  = nn.ReLU()

        self.use_activation_checkpointing = False
        self.checkpoint_use_reentrant = False
        self.checkpoint_preserve_rng_state = True

        self.n_conv_layers    = n_conv_layers
        self.n_conv_filters   = n_conv_filters
        self.conv_kernel_size = conv_kernel_size
        self.normalization    = resolve_normalization(normalization)

        # Gaussian kernels
        self.kernels = GaussianKernels(self.n_rhos, self.n_thetas, self.max_rho, init_sigma_rho, init_sigma_theta, self.n_feats, self.eps)

        # If conv_layers == 1, only use gaussian kernels + MLP
        if self.n_conv_layers == 1:

            # Input dim after flatten: n_feats * n_gauss.
            input_dim = self.n_feats * self.n_gauss

            # Auto-generate hidden channels: Start at 80, halve progressively towards emb_dim.
            # For n_mlp_layers=3, e.g., [80, 40, emb_dim=20] like MaSIF-site.
            self.channels = [input_dim]
            current_ch = 80  # Starting hidden size.
            for i in range(self.n_mlp_layers - 1):  # Hiddens before final.
                self.channels.append(current_ch)
                current_ch = max(current_ch // 2, self.emb_dim)  # Halve, but clamp >= emb_dim.
            self.channels.append(self.emb_dim)  # Final output channel.

            # FC layers: nn.Linear for each transition (input_dim -> ch1 -> ch2 -> ... -> emb_dim).
            if separated:
                self.norm_layers = nn.ModuleList()
                for f in range(self.n_feats):
                    feat_norm_layers = nn.ModuleList([
                        build_normalization(self.normalization, self.channels[i+1], eps=1e-5, dims=1)
                        for i in range(self.n_mlp_layers)
                    ])
                    self.norm_layers.append(feat_norm_layers)
                
                self.fc_layers = nn.ModuleList()
                for f in range(self.n_feats):
                    feat_fc_layers = nn.ModuleList()
                    for i in range(self.n_mlp_layers):
                        in_ch = self.n_gauss if i == 0 else self.channels[i]
                        out_ch = self.channels[i+1]
                        fc = nn.Linear(in_ch, out_ch)
                        nn.init.kaiming_uniform_(fc.weight, mode='fan_out', nonlinearity='relu')
                        feat_fc_layers.append(fc)
                    self.fc_layers.append(feat_fc_layers)
            else:
                self.norm_layers = nn.ModuleList([
                    build_normalization(self.normalization, self.channels[i+1], eps=1e-5, dims=1)
                    for i in range(self.n_mlp_layers)
                ])
                self.fc_layers = nn.ModuleList()
                for i in range(self.n_mlp_layers):
                    in_ch = self.channels[i]
                    out_ch = self.channels[i+1]
                    fc = nn.Linear(in_ch, out_ch)
                    nn.init.kaiming_uniform_(fc.weight, mode='fan_out', nonlinearity='relu')
                    self.fc_layers.append(fc)

        # If n_conv_layers > 1, use 2D CNN layers before MLP
        else:
            n_real_conv_layers = self.n_conv_layers - 1
            padding            = self.conv_kernel_size // 2

            if self.separated:
                self.conv_nets  = nn.ModuleList()
                self.conv_heads = nn.ModuleList()

                for _ in range(self.n_feats):
                    conv_blocks = []
                    in_ch = 1

                    for _ in range(n_real_conv_layers):
                        conv = nn.Conv2d(
                            in_channels  = in_ch,
                            out_channels = self.n_conv_filters,
                            kernel_size  = self.conv_kernel_size,
                            padding      = padding
                        )

                        nn.init.kaiming_uniform_(conv.weight, mode='fan_out', nonlinearity='relu')
                        if conv.bias is not None:
                            nn.init.zeros_(conv.bias)

                        conv_blocks.extend([
                            conv,
                            build_normalization(self.normalization, self.n_conv_filters, eps=1e-5, dims=2),
                            nn.ReLU(),
                        ])


                        in_ch = self.n_conv_filters

                    self.conv_nets.append(nn.Sequential(*conv_blocks))

                    conv_out_dim = self.n_conv_filters * self.n_rhos * self.n_thetas
                    head = nn.Sequential(
                        nn.Linear(conv_out_dim, max(self.emb_dim, 80)),
                        build_normalization(self.normalization, max(self.emb_dim, 80), eps=1e-5, dims=1),
                        nn.ReLU(),
                        nn.Linear(max(self.emb_dim, 80), self.emb_dim),
                    )

                    for layer in head:
                        if isinstance(layer, nn.Linear):
                            nn.init.kaiming_uniform_(layer.weight, mode='fan_out', nonlinearity='relu')
                            if layer.bias is not None:
                                nn.init.zeros_(layer.bias)

                    self.conv_heads.append(head)

            else:
                # One global CNN over all features as channels
                conv_blocks = []
                in_ch = self.n_feats

                for _ in range(n_real_conv_layers):
                    conv = nn.Conv2d(
                        in_channels=in_ch,
                        out_channels=self.n_conv_filters,
                        kernel_size=self.conv_kernel_size,
                        padding=padding
                    )
                    nn.init.kaiming_uniform_(conv.weight, mode='fan_out', nonlinearity='relu')
                    if conv.bias is not None:
                        nn.init.zeros_(conv.bias)

                    conv_blocks.extend([
                        conv,
                        build_normalization(self.normalization, self.n_conv_filters, eps=1e-5, dims=2),
                        nn.ReLU(),
                    ])

                    in_ch = self.n_conv_filters

                self.conv_net = nn.Sequential(*conv_blocks)

                conv_out_dim = self.n_conv_filters * self.n_rhos * self.n_thetas
                self.head = nn.Sequential(
                    nn.Linear(conv_out_dim, max(self.emb_dim, 80)),
                    build_normalization(self.normalization, max(self.emb_dim, 80), eps=1e-5, dims=1),
                    nn.ReLU(),
                    nn.Linear(max(self.emb_dim, 80), self.emb_dim),
                )

                for layer in self.head:
                    if isinstance(layer, nn.Linear):
                        nn.init.kaiming_uniform_(layer.weight, mode='fan_out', nonlinearity='relu')
                        if layer.bias is not None:
                            nn.init.zeros_(layer.bias)

    def enable_activation_checkpointing(
        self,
        enabled: bool = True,
        preserve_rng_state: bool = True,
        use_reentrant: bool = False,
    ) -> None:
        self.use_activation_checkpointing = bool(enabled)
        self.checkpoint_preserve_rng_state = bool(preserve_rng_state)
        self.checkpoint_use_reentrant = bool(use_reentrant)
        
    def forward(self, input_feat: torch.Tensor, rho_coords: torch.Tensor, theta_coords: torch.Tensor, mask: torch.Tensor, rotate: bool = True):
        """
        input_feat: Features per vertex (B, V, n_feats).
        rho_coords, theta_coords, mask: (B, V, 1)
        Returns: embeddings (B, emb_dim) as fingerprint per patch.
        """

        device = next(self.parameters()).device
        input_feat   = input_feat.to(device)
        rho_coords   = rho_coords.to(device)
        theta_coords = theta_coords.to(device)
        mask         = mask.to(device)

        B, V, F = input_feat.shape
        assert F == self.n_feats, "Input features must match n_feats"

        all_desc = []  # List to store descriptors per rotation

        def compute_rot(k, theta_coords, rho_coords, mask, input_feat):
            rho_coords   = rho_coords.to(device)
            theta_coords = theta_coords.to(device)
            mask         = mask.to(device)
            input_feat   = input_feat.to(device)

            theta_adj = (theta_coords + k * 2 * torch.pi / self.n_rotations) % (2 * torch.pi) # Adjusted theta for rotation (B, V, 1)
            gauss_activations = self.kernels(rho_coords, theta_adj)  # Gaussian activations (B, V, n_feats, n_gauss)

            # Expand mask from (B, V, 1) to (B, V, n_feats, 1) and apply to activations
            mask = mask.to(device=gauss_activations.device, dtype=gauss_activations.dtype)
            input_feat = input_feat.to(device=gauss_activations.device)
            gauss_activations = gauss_activations * mask.unsqueeze(2)

            if self.mean_gauss_activation:
                gauss_activations /= (gauss_activations.sum(dim=1, keepdim=True) + self.eps)
   
            # Gauss desc: Weight features and sum over vertices
            # gauss_activations (B,V,n_feats,n_gauss) * input_feat.unsqueeze(-1) (B,V,n_feats,1) = (B,V,n_feats,n_gauss)
            # sum(dim=1) aggregates over V -> (B, n_feats, n_gauss)
            gauss_desc = (gauss_activations * input_feat.unsqueeze(-1)).sum(dim=1)

            return gauss_desc

        if rotate:
            for k in range(self.n_rotations):
                gauss_desc = checkpoint(compute_rot, torch.tensor(k, device=device), theta_coords, rho_coords, mask, input_feat, use_reentrant=False)
                all_desc.append(gauss_desc)
        else:
            gauss_desc = compute_rot(torch.tensor(0, device=device), theta_coords, rho_coords, mask, input_feat)
            all_desc.append(gauss_desc)

        # Stack to (n_rotations, B, n_feats, n_gauss) and max pool over rotations for invariance
        all_desc = torch.stack(all_desc, dim=0)
        desc_max = all_desc.max(dim=0).values  # (B, n_feats, n_gauss)


        if self.n_conv_layers == 1:
            if self.separated:
                feat_descs = []
                for f in range(self.n_feats):
                    feat_desc = desc_max[:, f, :]  # (B, n_gauss)
                    for i in range(self.n_mlp_layers):
                        feat_desc = self.fc_layers[f][i](feat_desc)
                        feat_desc = self.norm_layers[f][i](feat_desc)
                        feat_desc = self.relu(feat_desc)    
                    feat_descs.append(feat_desc)  # List of (B, emb_dim)

                feat_descs = torch.stack(feat_descs, dim=1)  # (B, n_feats, emb_dim)
                return feat_descs # (B, n_feats, emb_dim)
            
            else:
                desc = desc_max.reshape(B, -1)
                for i in range(self.n_mlp_layers):
                    desc = self.fc_layers[i](desc)
                    desc = self.norm_layers[i](desc)
                    desc = self.relu(desc)
                    
                return desc # (B, emb_dim)
            
        else:
            polar_map = desc_max.reshape(B, self.n_feats, self.n_rhos, self.n_thetas)

            if self.separated:
                feat_descs = []

                for f in range(self.n_feats):
                    feat_map  = polar_map[:, f:f+1, :, :]
                    feat_map  = self.conv_nets[f](feat_map)
                    feat_map  = feat_map.reshape(B, -1)
                    feat_desc = self.conv_heads[f](feat_map)
                    feat_descs.append(feat_desc)

                feat_descs = torch.stack(feat_descs, dim=1)  # (B, n_feats, emb_dim)
                return feat_descs

            else:
                desc = self.conv_net(polar_map)  # (B, n_conv_filters, n_rhos, n_thetas)
                desc = desc.reshape(B, -1)
                desc = self.head(desc)
                return desc  # (B, emb_dim)
            
    def process(self, sample: dict, device: torch.device, max_patch_batch: int, need_graph: bool):
        input_feat   = sample["input_feat"].to(device)   # (B, V, n_feats)
        rho_coords   = sample["rho_coords"].to(device)   # (B, V, 1)
        theta_coords = sample["theta_coords"].to(device) # (B, V, 1)
        mask         = sample["mask"].to(device)         # (B, V, 1)

        geo_ordered_neighbors_idx = None
        geo_ordered_neighbors_dist = None

        if need_graph:
            geo_ordered_neighbors_idx  = sample['geo_ordered_neighbors_idx']
            geo_ordered_neighbors_dist = sample['geo_ordered_neighbors_dist']

        n_patches = input_feat.shape[0]
        if n_patches == 0:
            if self.separated:
                return torch.empty((0, self.n_feats, self.emb_dim), device=device)
            return torch.empty((0, self.emb_dim), device=device)

        embeddings = []
        for i in range(0, n_patches, max_patch_batch):
            input_feats_chunk = input_feat[i:i + max_patch_batch]   # (chunk_size, V, n_feats)
            rho_chunk         = rho_coords[i:i + max_patch_batch]   # (chunk_size, V, 1)
            theta_chunk       = theta_coords[i:i + max_patch_batch] # (chunk_size, V, 1)
            masks_chunk       = mask[i:i + max_patch_batch]         # (chunk_size, V, 1)

            use_checkpoint = self.use_activation_checkpointing and self.training
            if use_checkpoint:
                def _run(inp, rho, theta, msk):
                    return self(inp, rho, theta, msk)

                chunk_emb = checkpoint(
                    _run,
                    input_feats_chunk,
                    rho_chunk,
                    theta_chunk,
                    masks_chunk,
                    use_reentrant=self.checkpoint_use_reentrant,
                    preserve_rng_state=self.checkpoint_preserve_rng_state,
                )
            else:
                chunk_emb = self(input_feats_chunk, rho_chunk, theta_chunk, masks_chunk) # (chunk_size, n_feats, emb_dim) or (chunk_size, emb_dim) depending on separated
            embeddings.append(chunk_emb)

            del input_feats_chunk, rho_chunk, theta_chunk, masks_chunk, chunk_emb

        embeddings = torch.cat(embeddings, dim=0) # (n_patches, n_feats, emb_dim) or (n_patches, emb_dim)

        if need_graph:
            return embeddings, geo_ordered_neighbors_idx, geo_ordered_neighbors_dist
        
        return embeddings
