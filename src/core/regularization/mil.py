from dataclasses import dataclass

import torch
import torch.nn.functional as F

from core.enums.ModelOutput import ModelOutput


REGULARIZATION_NAMES = (
    "negative_topk",
    "positive_topk",
    "positive_background",
    "top_background_separation",
    "instance_entropy",
    "noisy_or",
    "contrastive",
    "patch_smooth",
    "attention_entropy",
    "attention_diversity",
    "gate_entropy",
    "bag_ranking",
)

INSTANCE_REGULARIZATION_NAMES = (
    "negative_topk",
    "positive_topk",
    "positive_background",
    "top_background_separation",
    "instance_entropy",
    "noisy_or",
)


@dataclass
class RegularizationLosses:
    components: dict[str, torch.Tensor]
    weighted_total: torch.Tensor

    def get(self, name: str) -> torch.Tensor:
        return self.components[name]


def cfg_get(cfg, name: str, default):
    return getattr(cfg, name, default)


def zero_loss(device) -> torch.Tensor:
    return torch.tensor(0.0, device=device)


def mean_or_zero(losses: list[torch.Tensor], device) -> torch.Tensor:
    if len(losses) == 0:
        return zero_loss(device)
    return torch.stack(losses).mean()


def output_to_logits_and_probs(x: torch.Tensor, cfg) -> tuple[torch.Tensor, torch.Tensor]:
    x = x.reshape(-1)

    if cfg.model_output_type == ModelOutput.LOGITS:
        logits = x
        probs = torch.sigmoid(logits)
        probs = torch.clamp(probs, cfg.smooth_eps, 1.0 - cfg.smooth_eps)
    else:
        probs = torch.clamp(x, cfg.smooth_eps, 1.0 - cfg.smooth_eps)
        logits = torch.logit(probs, eps=cfg.smooth_eps)

    return logits, probs


def resolve_top_k(
    n_items: int,
    frac: float,
    k_min: int = 1,
    k_max: int | None = None,
) -> int:
    if n_items <= 0:
        return 0

    k = max(k_min, int(frac * n_items))

    if k_max is not None:
        k = min(k, k_max)

    return min(k, n_items)


def supervised_contrastive_loss(
    embeds: torch.Tensor,
    labels: torch.Tensor,
    temperature: float,
    device,
) -> torch.Tensor:
    if embeds.size(0) < 2:
        return zero_loss(device)

    embeds = F.normalize(embeds, dim=1)
    sim = torch.mm(embeds, embeds.t()) / temperature

    mask_pos = (labels.unsqueeze(1) == labels.unsqueeze(0)).float()
    mask_pos.fill_diagonal_(0)

    exp_sim = torch.exp(sim)
    denom = exp_sim.sum(dim=1, keepdim=True) - exp_sim.diag().unsqueeze(1)
    log_prob = sim - torch.log(denom + 1e-8)

    return -(mask_pos * log_prob).sum(dim=1).div(mask_pos.sum(dim=1) + 1e-8).mean()


def patch_smoothness_loss(sample: dict, patch_emb: torch.Tensor | None, cfg, device) -> torch.Tensor:
    if patch_emb is None:
        return zero_loss(device)

    geo_idx = sample["geo_ordered_neighbors_idx"]
    geo_dist = sample["geo_ordered_neighbors_dist"]

    if geo_idx is None:
        return zero_loss(patch_emb.device)

    geo_idx = geo_idx.to(patch_emb.device)
    if geo_dist is not None:
        geo_dist = geo_dist.to(patch_emb.device)

    valid = geo_idx >= 0
    if not valid.any():
        return zero_loss(patch_emb.device)

    src = torch.arange(geo_idx.shape[0], device=patch_emb.device).unsqueeze(1).expand_as(geo_idx)
    src = src[valid]
    dst = geo_idx[valid]

    not_self = src != dst
    src = src[not_self]
    dst = dst[not_self]

    if src.numel() == 0:
        return zero_loss(patch_emb.device)

    diff = patch_emb[src] - patch_emb[dst]
    loss = (diff ** 2).sum(dim=1)

    if cfg.patch_smooth_use_dist and geo_dist is not None:
        dist = geo_dist[valid][not_self]
        weights = 1.0 / torch.clamp(dist, min=cfg.smooth_eps)
        loss = loss * weights

    return loss.mean()


def attention_entropy_loss(attention: torch.Tensor | None, cfg, device) -> torch.Tensor:
    """
    Compute attention entropy regularization.

    Supports three modes (set via ``cfg.attention_entropy_mode``):

    - ``"minimize"`` (default): penalizes high entropy → favours concentrated attention.
      Returns the normalized entropy directly.

    - ``"maximize"``: penalizes low entropy → favours spread-out attention.
      Returns (1 - normalized_entropy).

    - ``"target"``: penalizes deviation from ``cfg.attention_entropy_target``.
      Returns squared error between normalized entropy and target.

    The normalized entropy is in [0, 1] where 0 = one-hot attention,
    1 = uniform attention.
    """
    if attention is None:
        return zero_loss(device)

    attention = attention.reshape(-1)
    if attention.numel() <= 1:
        return zero_loss(attention.device)

    attention = torch.clamp(attention, min=cfg.smooth_eps, max=1.0)
    attention = attention / torch.clamp(attention.sum(), min=cfg.smooth_eps)
    entropy = -(attention * torch.log(attention)).sum()

    normalizer = torch.log(torch.tensor(float(attention.numel()), device=attention.device))
    normalized_entropy = entropy / torch.clamp(normalizer, min=cfg.smooth_eps)

    mode = str(getattr(cfg, "attention_entropy_mode", "minimize") or "minimize").strip().lower()

    if mode == "maximize":
        # Penalize low entropy → encourage spread
        return 1.0 - normalized_entropy
    elif mode == "target":
        target = float(getattr(cfg, "attention_entropy_target", 0.3))
        target = max(0.0, min(1.0, target))
        return (normalized_entropy - target).pow(2)
    else:
        # Default: "minimize" → penalize high entropy
        return normalized_entropy


def attention_diversity_loss(
    attentions: list[torch.Tensor | None],
    cfg,
    device,
) -> torch.Tensor:
    """
    Compute multi-head attention diversity loss.

    For each bag that has multi-head attention (shape (H, N) with H > 1),
    penalize heads whose attention vectors are too similar (cosine similarity
    above ``cfg.attention_diversity_tau``).

    If ``attentions`` is empty or all entries are None or single-head, returns 0.
    """
    if not attentions:
        return zero_loss(device)

    tau = float(getattr(cfg, "attention_diversity_tau", 0.6))
    eps = float(getattr(cfg, "smooth_eps", 1e-8))

    losses = []
    for attn in attentions:
        if attn is None:
            continue
        # attn shape: (H, N) for multi-head, (N,) for single-head
        if attn.ndim == 1:
            continue  # single head, no diversity to compute
        if attn.shape[0] <= 1:
            continue

        H = attn.shape[0]
        normed = torch.nn.functional.normalize(attn, p=2, dim=-1, eps=eps)
        sim = normed @ normed.t()  # (H, H)
        mask = ~torch.eye(H, dtype=torch.bool, device=attn.device)
        off_diag = sim[mask]
        penalty = torch.clamp(off_diag - tau, min=0.0).pow(2)
        if penalty.numel() > 0:
            losses.append(penalty.mean())

    if not losses:
        return zero_loss(device)
    return torch.stack(losses).mean()


def bag_ranking_loss(
    bag_outputs: torch.Tensor,
    labels: torch.Tensor,
    cfg,
    device,
) -> torch.Tensor:
    """
    Bag-level ranking loss: encourages positive bags to score higher than
    negative bags.

    For each positive-negative pair within the batch:
        L_rank = max(0, margin - score_pos + score_neg)

    If the batch has only positive or only negative bags, returns 0.

    Parameters
    ----------
    bag_outputs : Tensor of shape (B,)
        Bag-level predictions (logits or probabilities).
    labels : Tensor of shape (B,)
        Binary labels (0 or 1).
    cfg : config object with attributes:
        bag_ranking_margin : float (default 1.0)
    """
    margin = float(getattr(cfg, "bag_ranking_margin", 1.0))

    pos_mask = labels > 0.5
    neg_mask = ~pos_mask

    if not pos_mask.any() or not neg_mask.any():
        return zero_loss(device)

    pos_scores = bag_outputs[pos_mask]  # (n_pos,)
    neg_scores = bag_outputs[neg_mask]  # (n_neg,)

    # All pairs: (n_pos, n_neg)
    diff = pos_scores.unsqueeze(1) - neg_scores.unsqueeze(0)  # (n_pos, n_neg)
    loss = torch.clamp(margin - diff, min=0.0)
    return loss.mean()


def gate_entropy_loss(feature_weights: torch.Tensor | None, cfg, device) -> torch.Tensor:
    if feature_weights is None:
        return zero_loss(device)

    w = torch.clamp(feature_weights, cfg.smooth_eps, 1.0)
    return -(w * torch.log(w)).sum(dim=1).mean()


def compute_regularization_losses(
    cfg,
    device,
    labels: torch.Tensor,
    bag_embeds: list[torch.Tensor | None],
    patch_samples: list[dict],
    patch_embeds: list[torch.Tensor | None],
    instance_outputs: list[torch.Tensor | None],
    attentions: list[torch.Tensor | None],
    feature_weights: list[torch.Tensor | None],
) -> RegularizationLosses:
    components = {name: zero_loss(device) for name in REGULARIZATION_NAMES}
    weighted_total = zero_loss(device)

    if cfg_get(cfg, "use_contrastive_loss", False):
        valid_bag_embeds = [x for x in bag_embeds if x is not None]
        if len(valid_bag_embeds) == len(bag_embeds) and len(valid_bag_embeds) > 1:
            components["contrastive"] = supervised_contrastive_loss(
                embeds=torch.stack(valid_bag_embeds),
                labels=labels,
                temperature=cfg.contrast_temp,
                device=device,
            )
            weighted_total = weighted_total + cfg.lambda_contrast * components["contrastive"]

    if cfg_get(cfg, "use_patch_smooth_loss", False):
        losses = [
            patch_smoothness_loss(sample, patch_embed, cfg, device)
            for sample, patch_embed in zip(patch_samples, patch_embeds)
            if patch_embed is not None
        ]
        components["patch_smooth"] = mean_or_zero(losses, device)
        if len(losses) > 0:
            weighted_total = weighted_total + cfg.lambda_patch_smooth * components["patch_smooth"]

    if cfg_get(cfg, "use_attention_entropy_loss", False):
        losses = [
            attention_entropy_loss(attention, cfg, device)
            for attention in attentions
            if attention is not None
        ]
        components["attention_entropy"] = mean_or_zero(losses, device)
        if len(losses) > 0:
            weighted_total = weighted_total + cfg.lambda_attention_entropy * components["attention_entropy"]

    if cfg_get(cfg, "use_gate_entropy_loss", False):
        losses = [
            gate_entropy_loss(weights, cfg, device)
            for weights in feature_weights
            if weights is not None
        ]
        components["gate_entropy"] = mean_or_zero(losses, device)
        if len(losses) > 0:
            weighted_total = weighted_total + cfg_get(cfg, "lambda_gate_entropy", 0.001) * components["gate_entropy"]

    if cfg_get(cfg, "use_attention_diversity_loss", False):
        components["attention_diversity"] = attention_diversity_loss(attentions, cfg, device)
        lambda_div = float(getattr(cfg, "lambda_attention_diversity", 0.01))
        weighted_total = weighted_total + lambda_div * components["attention_diversity"]

    if cfg_get(cfg, "use_bag_ranking_loss", False):
        # bag_outputs must be passed as a kwarg; see Lightning._step for wiring
        components["bag_ranking"] = zero_loss(device)
        lambda_rank = float(getattr(cfg, "bag_ranking_weight", 0.0))

    instance_losses = compute_instance_regularization_losses(
        cfg=cfg,
        device=device,
        instance_outputs=instance_outputs,
        labels=labels,
    )

    for name, value in instance_losses.components.items():
        components[name] = value

    weighted_total = weighted_total + instance_losses.weighted_total
    return RegularizationLosses(components=components, weighted_total=weighted_total)


def compute_instance_regularization_losses(
    cfg,
    device,
    instance_outputs: list[torch.Tensor | None],
    labels: torch.Tensor,
) -> RegularizationLosses:
    negative_topk_losses = []
    positive_topk_losses = []
    positive_background_losses = []
    top_background_separation_losses = []
    instance_entropy_losses = []
    noisy_or_losses = []

    for instance_output, label in zip(instance_outputs, labels):
        if instance_output is None:
            continue

        instance_logits, instance_probs = output_to_logits_and_probs(instance_output, cfg)
        n_patches = instance_logits.numel()

        if n_patches == 0:
            continue

        is_positive = bool((label > 0.5).detach().item())
        is_negative = not is_positive

        if cfg_get(cfg, "use_negative_topk_loss", False) and is_negative:
            k = resolve_top_k(
                n_items=n_patches,
                frac=cfg_get(cfg, "negative_topk_frac", 0.05),
                k_min=cfg_get(cfg, "negative_topk_min", 1),
                k_max=cfg_get(cfg, "negative_topk_max", 50),
            )

            if k > 0:
                topk_logits = torch.topk(instance_logits, k=k, largest=True).values
                negative_topk_losses.append(
                    F.binary_cross_entropy_with_logits(
                        topk_logits,
                        torch.zeros_like(topk_logits),
                    )
                )

        if cfg_get(cfg, "use_positive_topk_loss", False) and is_positive:
            k = resolve_top_k(
                n_items=n_patches,
                frac=cfg_get(cfg, "positive_topk_frac", 0.03),
                k_min=cfg_get(cfg, "positive_topk_min", 1),
                k_max=cfg_get(cfg, "positive_topk_max", 50),
            )

            if k > 0:
                topk_logits = torch.topk(instance_logits, k=k, largest=True).values
                topk_mean_logit = topk_logits.mean()
                positive_topk_losses.append(
                    F.binary_cross_entropy_with_logits(
                        topk_mean_logit,
                        torch.ones_like(topk_mean_logit),
                    )
                )

        if cfg_get(cfg, "use_positive_background_loss", False) and is_positive:
            k = resolve_top_k(
                n_items=n_patches,
                frac=cfg_get(cfg, "background_exclude_topk_frac", 0.05),
                k_min=1,
                k_max=None,
            )

            if 0 < k < n_patches:
                topk_indices = torch.topk(instance_logits, k=k, largest=True).indices
                background_mask = torch.ones(
                    n_patches,
                    dtype=torch.bool,
                    device=instance_logits.device,
                )
                background_mask[topk_indices] = False

                if background_mask.any():
                    positive_background_losses.append(instance_probs[background_mask].mean())

        if cfg_get(cfg, "use_top_background_separation_loss", False) and is_positive:
            k = resolve_top_k(
                n_items=n_patches,
                frac=cfg_get(cfg, "separation_topk_frac", 0.05),
                k_min=1,
                k_max=None,
            )

            if 0 < k < n_patches:
                topk = torch.topk(instance_logits, k=k, largest=True)
                topk_logits = topk.values
                topk_indices = topk.indices

                background_mask = torch.ones(
                    n_patches,
                    dtype=torch.bool,
                    device=instance_logits.device,
                )
                background_mask[topk_indices] = False

                if background_mask.any():
                    top_mean = topk_logits.mean()
                    background_mean = instance_logits[background_mask].mean()
                    margin = cfg_get(cfg, "separation_margin", 1.0)
                    top_background_separation_losses.append(
                        torch.relu(margin - (top_mean - background_mean))
                    )

        if cfg_get(cfg, "use_instance_entropy_loss", False):
            p = torch.clamp(instance_probs, cfg.smooth_eps, 1.0 - cfg.smooth_eps)
            entropy = -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p))
            instance_entropy_losses.append(entropy.mean())

        if cfg_get(cfg, "use_noisy_or_loss", False):
            k = resolve_top_k(
                n_items=n_patches,
                frac=cfg_get(cfg, "noisy_or_topk_frac", 0.05),
                k_min=1,
                k_max=cfg_get(cfg, "noisy_or_topk_max", 50),
            )

            if k > 0:
                topk_logits = torch.topk(instance_logits, k=k, largest=True).values
                topk_probs = torch.sigmoid(topk_logits)
                topk_probs = torch.clamp(topk_probs, cfg.smooth_eps, 1.0 - cfg.smooth_eps)

                noisy_or_prob = 1.0 - torch.prod(1.0 - topk_probs)
                noisy_or_prob = torch.clamp(noisy_or_prob, cfg.smooth_eps, 1.0 - cfg.smooth_eps)

                noisy_or_losses.append(
                    F.binary_cross_entropy(
                        noisy_or_prob,
                        label.reshape(()),
                    )
                )

    components = {name: zero_loss(device) for name in INSTANCE_REGULARIZATION_NAMES}
    components["negative_topk"] = mean_or_zero(negative_topk_losses, device)
    components["positive_topk"] = mean_or_zero(positive_topk_losses, device)
    components["positive_background"] = mean_or_zero(positive_background_losses, device)
    components["top_background_separation"] = mean_or_zero(top_background_separation_losses, device)
    components["instance_entropy"] = mean_or_zero(instance_entropy_losses, device)
    components["noisy_or"] = mean_or_zero(noisy_or_losses, device)

    weighted_total = zero_loss(device)
    if len(negative_topk_losses) > 0:
        weighted_total = weighted_total + cfg_get(cfg, "lambda_negative_topk", 0.1) * components["negative_topk"]
    if len(positive_topk_losses) > 0:
        weighted_total = weighted_total + cfg_get(cfg, "lambda_positive_topk", 0.1) * components["positive_topk"]
    if len(positive_background_losses) > 0:
        weighted_total = weighted_total + cfg_get(cfg, "lambda_positive_background", 0.02) * components["positive_background"]
    if len(top_background_separation_losses) > 0:
        weighted_total = (
            weighted_total
            + cfg_get(cfg, "lambda_top_background_separation", 0.05) * components["top_background_separation"]
        )
    if len(instance_entropy_losses) > 0:
        weighted_total = weighted_total + cfg_get(cfg, "lambda_instance_entropy", 0.005) * components["instance_entropy"]
    if len(noisy_or_losses) > 0:
        weighted_total = weighted_total + cfg_get(cfg, "lambda_noisy_or", 0.05) * components["noisy_or"]

    return RegularizationLosses(components=components, weighted_total=weighted_total)
