"""Flat acquisition over public records in stable key order."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

def _legal_scores(logits: Tensor, mask: Tensor) -> Tensor:
    # A fully padded menu has a dummy action at zero. It never earns a reward,
    # consumes budget or contributes to the gradient. Buckets always have C >= 1.
    first = torch.arange(logits.shape[-1], device=logits.device) == 0
    empty = mask.sum(-1, keepdim=True) == 0
    return torch.where(empty & first, 0., logits.masked_fill(~mask, -torch.inf))


def choose(logits: Tensor, mask: Tensor, training: bool) -> Tensor:
    """Use Gumbel-max for exploration, first public key on exact evaluation ties."""
    scores = logits
    if training:
        # -log(Exp(1)) is standard Gumbel. This avoids multinomial's checking
        # path, which can read device scalars back to the host.
        scores = scores - torch.empty_like(scores).exponential_().log()
    return _legal_scores(scores, mask).argmax(-1)
