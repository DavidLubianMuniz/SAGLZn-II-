import torch
import torch.nn as nn
import torch.nn.functional as F

# This class implements n_rhos * n_thetas Gaussian kernels, each allow to have different mu and sigma per feature and calculates de Gaussian activations
# for Rho and Theta separately. This allow to create only one kernel for all features and bins and manage everything in one class.

class GaussianKernels(nn.Module):
    def __init__(
        self, 
        n_rhos: int = 5,                # Number of radial bins.
        n_thetas: int = 16,             # Number of angular bins.
        max_rho: float = 12.0,          # Maximum geodesic radius of the patch
        init_sigma_rho: float = 1.5,    # Initial sigma_rho = max_rho / 8 = 1.5 stdev for rho
        init_sigma_theta: float = 1.0,  # Initial stdev for theta
        n_feats: int = 5,               # Number of features
        eps: float = 1e-6,              # Epsilon
    ):
        super(GaussianKernels, self).__init__()

        self.n_rhos   = n_rhos
        self.n_thetas = n_thetas
        self.n_gauss  = n_rhos * n_thetas  # Total bins: Rho x Theta
        self.eps      = eps
        self.n_feats  = n_feats

        # Initialize grid coordinates for mu. This ensures systematic initial coverage of the patch and avoids random initialization.
        # grid_rho and grid_theta are 2D tensors of shape (n_rhos, n_thetas), in grid_rho the initial values for rho are repeated across columns,
        # in grid_theta the initial values for theta are repeated across rows. So when flattened, they correspond to the bins.

        grid_rho             = torch.linspace(0, max_rho, self.n_rhos + 1)[1:].float()          # Positive radius values, excluding zero.
        grid_theta           = torch.linspace(0, 2 * torch.pi, self.n_thetas + 1)[:-1].float()  # Angles from 0 to 2pi, excluding endpoint.
        grid_rho, grid_theta = torch.meshgrid(grid_rho, grid_theta, indexing='ij')              # Shape (n_rhos, n_thetas).
        init_mu_rho          = grid_rho.flatten()[None, :]                                      # (1, n_gauss): flatten for bin vector.
        init_mu_theta        = grid_theta.flatten()[None, :]                                    # Same for theta.

        # Learnable parameters: (n_feats, n_gauss) to allow mu/sigma per feature per bin. Each feature may need different centers/widths (mu / sigma).
        
        # (n_feats, n_gauss)
        self.mu_rho      = nn.Parameter(init_mu_rho.repeat(n_feats, 1))                        
        self.mu_theta    = nn.Parameter(init_mu_theta.repeat(n_feats, 1))                      
        self.sigma_rho   = nn.Parameter(torch.full((n_feats, self.n_gauss), init_sigma_rho))  
        self.sigma_theta = nn.Parameter(torch.full((n_feats, self.n_gauss), init_sigma_theta))
    
    def forward(self, rho: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        """
        Calculates separable Gaussian activations for rho and theta, multiplied for 2D weighting per bin, for all features simultaneously.

        - rho:   (B, V, 1) One Rho   per vertex per Batch (pathches).
        - theta: (B, V, 1) One Theta per vertex per Batch (patches).

        Returns: (B, V, n_feats, n_gauss)

        Each vertex is weighted according to its polar position relative to all n_gauss bins and all n_feats simultaneously. 
        This emulates a geometric convolution. So each kernel does not provide only 1 weight per vertex, but n_feats weights (one per feature), this
        allows more flexibility as each feature can have its own Gaussian parameters (mu/sigma) but requires more data to train.

        Independent Rho and Theta for efficiency, no 2D covariance. Vectorized over features to avoid loops, improving performance without 
        loss of functionality.

        """

        # Expand Rho and Theta from (B, V, 1) to (B, V, 1, 1) 
        rho   = rho  [..., None]
        theta = theta[..., None]

        device = self.mu_rho.device 
        rho = rho.to(device)
        theta = theta.to(device)

        # The expansion is required to operate with mu_rho and mu_theta / sigma_rho and sigma_theta of shape (n_feats, n_gauss),
        # so tho and theta are (B, V, 1, 1) and the mentioned parameters are (1, 1, n_feats, n_gauss) after broadcasting.
        # The result is (B, V, n_feats, n_gauss).

        # Gaussian 1D (exp(- (coord - mu)^2 / (sigma^2 + eps))), vectorized over n_feats.

        # (B, V, 1, 1) - (1, 1, n_feats, n_gauss) / (1, 1, n_feats, n_gauss)  => (B, V, n_feats, n_gauss)
        gauss_rho   = torch.exp(- (rho   - self.mu_rho  [None, None, :]) ** 2 / (self.sigma_rho  [None, None, :] ** 2 + self.eps))

        delta_theta = theta - self.mu_theta[None, None, :]
        delta_theta = (delta_theta + torch.pi) % (2 * torch.pi) - torch.pi
        gauss_theta = torch.exp(- delta_theta ** 2 / (self.sigma_theta[None, None, :] ** 2 + self.eps))

        # Multiply separable Gaussians to get 2D Gaussian activations per bin. This gets (B, V, n_feats, n_gauss). So there is one weight per
        # vertex, per bin, per feature for each patch in the batch.
        return gauss_rho * gauss_theta