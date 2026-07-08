import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import psutil

class MILHybrid(nn.Module):
    def __init__(
        self,
        cnn_model: nn.Module,                 # CNN model to extract embeddings per patch
        emb_dim: int = 80,                    # Dimension of the embeddings from the CNN
        hidden_dim: int = 128,                # Hidden dimension for classifiers/poolings
        emb_pooling_type: str = 'attention',  # Pooling type: 'mean', 'max', 'attention', 'gmean', or 'lse' for the embedding branch
        inst_pooling_type: str = 'attention', # Pooling type for instance branch: 'mean', 'max', 'attention', 'gmean', or 'lse'
        max_patch_batch: int = 32,            # Max number of patches to process at once
        num_instance_levels: int = 2,         # Number of parallel levels in instance branch
        p: float = 4.0,                       # Power for generalized mean pooling (if pooling_type='gmean')
        temperature: float = 1.0              # Temperature for scaling logits before sigmoid
    ):
        super().__init__()  
        self.cnn = cnn_model
        self.emb_pooling_type = emb_pooling_type
        self.inst_pooling_type = inst_pooling_type
        self.max_patch_batch = max_patch_batch
        self.num_instance_levels = num_instance_levels
        self.p = p
        self.temperature = temperature
        
        # Embedding branch: transform embeddings before pooling
        self.embed_fc = nn.Linear(emb_dim, hidden_dim)
        nn.init.kaiming_uniform_(self.embed_fc.weight, mode='fan_out', nonlinearity='relu')
        
        self.instance_levels = nn.ModuleList()
        dims = [hidden_dim // (2 ** i) for i in range(num_instance_levels)]
        for d in dims:
            fc1 = nn.Linear(emb_dim, d)
            nn.init.kaiming_uniform_(fc1.weight, mode='fan_out', nonlinearity='relu')
            fc2 = nn.Linear(d, 1)
            nn.init.kaiming_uniform_(fc2.weight, mode='fan_out', nonlinearity='linear')
            fc2.bias.data.zero_()
            self.instance_levels.append(nn.Sequential(fc1, nn.ReLU(), fc2))  # Sequential inside parallel

        # Attention for pooling (shared across branches if 'attention')
        if self.emb_pooling_type == 'attention':
            self.embed_attention_V = nn.Sequential(  # Separate for embeddings if needed
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.Tanh()
            )
            self.embed_attention_U = nn.Linear(hidden_dim // 2, 1)

        if self.inst_pooling_type == 'attention':
            self.attention_V = nn.Sequential(
                nn.Linear(1, hidden_dim // 2),  # From prob (1) to small hidden
                nn.Tanh()
            )
            self.attention_U = nn.Linear(hidden_dim // 2, 1)
        
        # HFF: Fuse pooled instances + pooled embed
        in_dim = len(self.instance_levels) + hidden_dim  # N scalars + embed vector
        self.final_fc = nn.Linear(in_dim, 1)
        nn.init.kaiming_uniform_(self.final_fc.weight, mode='fan_out', nonlinearity='linear')
        self.final_fc.bias.data.zero_()

    def forward(
        self,
        patches: list,       # List of dicts per patch: {'input_feat': tensor (1,V,F), ...}
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Hybrid MIL: Processes patches to embeddings, then instance (multi-level probs) and embedding branches.
        Returns: bag_prob (scalar), per_patch_probs (N_patches, 1) for interpretability.
        """
        N_patches = len(patches)
        if N_patches == 0:
            return torch.tensor(0.0), torch.tensor([])  # empty bag
        
        start = time.time()
        embeddings = []
        max_batch = self.max_patch_batch
        while True:
            try:
                for i in range(0, N_patches, max_batch):
                    chunk = patches[i:i + max_batch]
                    input_feats  = torch.cat([p['input_feat']   for p in chunk], dim=0).squeeze(1)
                    rho_coords   = torch.cat([p['rho_coords']   for p in chunk], dim=0).squeeze(1)
                    theta_coords = torch.cat([p['theta_coords'] for p in chunk], dim=0).squeeze(1)
                    masks        = torch.cat([p['mask']         for p in chunk], dim=0).squeeze(1)
                    
                    chunk_emb = self.cnn(input_feats, rho_coords, theta_coords, masks)
                    embeddings.append(chunk_emb)
                    
                    del input_feats, rho_coords, theta_coords, masks
                    torch.cuda.empty_cache()
                break
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    print(f"[MILHybrid] OOM with batch {max_batch}; reducing to {int(max_batch * 0.8)}")
                    max_batch = int(max_batch * 0.8)
                    torch.cuda.empty_cache()
                    embeddings = []
                else:
                    raise e
        
        embeddings = torch.cat(embeddings, dim=0)  # (N_patches, emb_dim)
        
        # Embedding branch
        h = self.embed_fc(embeddings)  # (N, hidden_dim)    
        if self.emb_pooling_type == 'mean':
            bag_embed = h.mean(dim=0)
        elif self.emb_pooling_type == 'max':
            bag_embed = h.max(dim=0)[0]
        elif self.emb_pooling_type == 'attention':
            a_V = self.embed_attention_V(h)
            a_U = self.embed_attention_U(a_V)
            a = F.softmax(a_U, dim=0)
            bag_embed = torch.mm(a.transpose(1, 0), h).squeeze(0)
        elif self.emb_pooling_type == 'gmean':
            powered = torch.pow(torch.clamp(h, min=1e-6), self.p)  # Avoid nan/neg
            mean_powered = powered.mean(dim=0)
            bag_embed = torch.pow(mean_powered, 1 / self.p)
        elif self.emb_pooling_type == 'lse':
            scaled = h / self.temperature
            max_val = scaled.max(dim=0, keepdim=True)[0] 
            exp_shifted = torch.exp(scaled - max_val)
            sum_exp = exp_shifted.sum(dim=0)
            bag_embed = self.temperature * (torch.log(sum_exp) + max_val.squeeze(0))
        
        # Instance branch: multi-level parallel

        bag_logit_levels = []   # List of scalars (pooled per level)
        patch_probs = []       # List of (N_patches, 1) per level for interpretability
        for level in self.instance_levels:
            inst_logits = level(embeddings)  # (N, 1)
            
            if self.inst_pooling_type == 'mean':
                bag_logits = inst_logits.mean(dim=0)
            elif self.inst_pooling_type == 'gmean':
                clamped_logits = torch.clamp(inst_logits, min=0.0)
                bag_logits = (clamped_logits ** self.p).mean(dim=0) ** (1 / self.p)
            elif self.inst_pooling_type == 'max':
                bag_logits = inst_logits.max(dim=0)[0]
            elif self.inst_pooling_type == 'lse':
                bag_logits = (1 / self.temperature) * torch.logsumexp(self.temperature * inst_logits, dim=0)
            elif self.inst_pooling_type == 'attention':
                a_V = self.attention_V(inst_logits)   # (N, hidden_dim//2)
                a_U = self.attention_U(a_V) # (N, 1)
                a = F.softmax(a_U, dim=0)   # (N, 1) normalized
                bag_logits = torch.mm(a.transpose(1, 0), inst_logits).squeeze(0)
            else:
                raise ValueError(f"Unknown pooling_type: {self.pooling_type}")

            bag_logit_levels.append(bag_logits)
            patch_probs.append(torch.sigmoid(inst_logits / self.temperature))

        # HFF: Concat pooled instances + bag_embed
        fused = torch.cat(bag_logit_levels + [bag_embed], dim=0)  # 1D tensor
        bag_prob = torch.sigmoid(self.final_fc(fused))
        bag_prob = torch.clamp(bag_prob, min=1e-6, max=1.0 - 1e-6)
        
        return bag_prob, patch_probs, bag_embed