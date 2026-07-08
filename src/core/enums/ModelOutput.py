from enum import Enum

class ModelOutput(str, Enum):
    PROBABILITIES = "probabilities"
    LOGITS        = "logits"