from core.data.dataclasses.PoolerConfig import PoolerConfig
from core.enums.Pooler import Pooler
from core.poolers.AttentionPooler import AttentionPooler
from core.poolers.BasePooler import BasePooler
from core.poolers.GmeanPooler import GMeanPooler
from core.poolers.LsePooler import LSEPooler
from core.poolers.MaxPooler import MaxPooler
from core.poolers.MultiHeadAttentionPooler import MultiHeadAttentionPooler
from core.poolers.TopKPooler import TopKPooler


def build_pooler(pooler_config: PoolerConfig) -> BasePooler:
    """
    Instantiate a pooler from `pooler_config`.

    The kwargs dict is forwarded verbatim to the matching pooler's __init__.
    Passing an unsupported key raises immediately, which is intentional for
    these experiment scripts.
    """

    pooling_type = pooler_config.pooling_type
    kwargs = dict(pooler_config.kwargs)

    if pooling_type == Pooler.MAX:
        return MaxPooler(**kwargs)
    if pooling_type == Pooler.TOPK:
        return TopKPooler(**kwargs)
    if pooling_type == Pooler.GMEAN:
        return GMeanPooler(**kwargs)
    if pooling_type == Pooler.LSE:
        return LSEPooler(**kwargs)
    if pooling_type == Pooler.ATTENTION:
        num_heads = kwargs.pop("num_heads", 1)
        if num_heads > 1:
            return MultiHeadAttentionPooler(
                num_heads=num_heads,
                diversity_tau=kwargs.pop("attention_diversity_tau", 0.6),
                **kwargs,
            )
        return AttentionPooler(**kwargs)
    if pooling_type == Pooler.GRAPH_ATTENTION:
        from core.poolers.GraphAttentionPooler import GraphAttentionPooler
        return GraphAttentionPooler(eps=pooler_config.eps, **kwargs)

    raise ValueError(f"Unsupported pooler type: {pooling_type}")
