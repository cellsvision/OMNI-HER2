import torch
from torch.nn.functional import max_pool2d


def get_local_maxima(heatmap, threshold=0.3, window_size=5):
    """Return peak positions as (row, column) pairs."""
    pooled = max_pool2d(heatmap[None], window_size, stride=1, padding=window_size // 2)[0]
    return torch.nonzero((pooled == heatmap) & (heatmap > threshold)).cpu().numpy()
