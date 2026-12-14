import torch
from torch import nn


class HeatmapFocalLoss(nn.Module):
    """
    Focal regression loss for sparse heatmaps.
    """
    def __init__(self, alpha=2.0, beta=4.0, threshold=0.1, reduction='sum'):
        super(HeatmapFocalLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.threshold = threshold
        self.reduction = reduction
        
    def forward(self, prediction, target):

        mse = (prediction - target) ** 2
        

        positive_mask = (target > self.threshold).float()
        negative_mask = (target <= self.threshold).float()
        

        pos_weight = (target + 1e-8) ** 0.5
        pos_modulation = (mse.detach() + 1e-8) ** (self.alpha / 2)
        pos_loss = self.beta * pos_weight * pos_modulation * mse * positive_mask
        

        neg_modulation = torch.clamp(mse.detach(), min=1e-8) ** (self.alpha / 2)
        neg_loss = neg_modulation * mse * negative_mask
        
        total_loss = pos_loss + neg_loss
        
        if self.reduction == 'sum':
            return total_loss.sum()
        elif self.reduction == 'mean':
            return total_loss.mean()
        else:
            return total_loss
