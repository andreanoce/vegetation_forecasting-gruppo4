"""Trasformazione comune delle tre uscite neurali per indice."""
import torch
from torch.nn.functional import softplus


def ordered_quantiles(anchor: torch.Tensor, delta: torch.Tensor,
                      low_width: torch.Tensor, high_width: torch.Tensor) -> torch.Tensor:
    """Mediana residua sull'anchor e semilarghezze positive, con asse finale Q."""
    median = anchor.unsqueeze(1) + delta
    return torch.stack((median - softplus(low_width), median, median + softplus(high_width)), dim=-1)
