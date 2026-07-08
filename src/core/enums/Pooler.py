from enum import Enum

class Pooler(str, Enum):
    ATTENTION       = "attention"
    GMEAN           = "gmean"
    GRAPH_ATTENTION = "graph_attention"
    LSE             = "lse"
    MAX             = "max"
    TOPK            = "topk"
