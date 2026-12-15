import torch
from torch.nn.functional import softplus


def ordered_quantiles(anchor: torch.Tensor, delta: torch.Tensor,
                      low_width: torch.Tensor, high_width: torch.Tensor) -> torch.Tensor:
    """Costruisce quantili ordinati da mediana e semilarghezze positive."""
    median = anchor.unsqueeze(1) + delta
    return torch.stack((median - softplus(low_width), median, median + softplus(high_width)), dim=-1)
