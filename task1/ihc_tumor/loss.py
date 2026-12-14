# ------------------------------------------------------------------------------
# Modified based on https://github.com/HRNet/HRNet-Semantic-Segmentation
# ------------------------------------------------------------------------------
import torch
import torch.nn as nn
from torch.nn import functional as F
import numpy as np

class CrossEntropy(nn.Module):
    def __init__(self, cfg, ignore_label=-1, weight=None):
        super(CrossEntropy, self).__init__()
        self.balance_weights = cfg.LOSS.BALANCE_WEIGHTS
        self.sb_weights = cfg.LOSS.SB_WEIGHTS
        self.ignore_label = ignore_label
        self.criterion = nn.CrossEntropyLoss(
            weight=weight,
            ignore_index=ignore_label
        )

    def _forward(self, score, target):

        loss = self.criterion(score, target)

        return loss

    def forward(self, score, target):

        if not isinstance(score, (list, tuple)):
            score = [score]

        balance_weights = self.balance_weights
        sb_weights = self.sb_weights
        if len(balance_weights) == len(score):
            return sum([w * self._forward(x, target) for (w, x) in zip(balance_weights, score)])
        elif len(score) == 1:
            return sb_weights * self._forward(score[0], target)

        else:
            raise ValueError("lengths of prediction and target are not identical!")


class OhemCrossEntropy(nn.Module):
    def __init__(self, cfg, ignore_label=-1, thres=0.7,
                 min_kept=100000, weight=None,
                 min_kept_ratio=0.0, per_class=False,
                 class_kept_ratios=None):
        super(OhemCrossEntropy, self).__init__()
        self.thresh = thres
        self.min_kept = max(1, min_kept)
        self.min_kept_ratio = max(0.0, float(min_kept_ratio))
        self.per_class = per_class
        self.balance_weights = cfg.LOSS.BALANCE_WEIGHTS
        self.sb_weights = cfg.LOSS.SB_WEIGHTS
        self.ignore_label = ignore_label
        self.num_classes = cfg.DATASET.NUM_CLASSES


        if class_kept_ratios is not None:
            if isinstance(class_kept_ratios, (list, tuple)):
                self.class_kept_ratios = np.array(class_kept_ratios, dtype=np.float32)
            else:
                self.class_kept_ratios = class_kept_ratios
            print(f"OHEM per-class kept ratios: {self.class_kept_ratios}")
        else:

            self.class_kept_ratios = np.ones(self.num_classes, dtype=np.float32)

        self.criterion = nn.CrossEntropyLoss(
            weight=weight,
            ignore_index=ignore_label,
            reduction='none'
        )

    def _ce_forward(self, score, target):


        loss = self.criterion(score, target)
        loss = loss.reshape(-1)
        flat_target = target.reshape(-1)

        if self.ignore_label is not None and self.ignore_label >= 0:
            valid_mask = flat_target != self.ignore_label
            if valid_mask.any():
                loss = loss[valid_mask]
            else:
                return loss.new_tensor(0.0)

        return loss.mean()

    def _ohem_forward(self, score, target, **kwargs):

        n, c, h, w = score.size()
        pixel_losses = self.criterion(score, target).contiguous().view(-1)
        target_flat = target.contiguous().view(-1)
        valid_mask = target_flat != self.ignore_label

        if not valid_mask.any():
            return pixel_losses.new_tensor(0.0)

        probs = F.softmax(score, dim=1)
        probs = probs.permute(0, 2, 3, 1).contiguous().view(-1, c)

        gather_index = target_flat.clone()
        gather_index[~valid_mask] = 0
        true_probs = probs[torch.arange(probs.size(0), device=probs.device, dtype=torch.long), gather_index]

        valid_losses = pixel_losses[valid_mask]
        valid_probs = true_probs[valid_mask].detach()
        valid_targets = target_flat[valid_mask]

        num_valid = valid_losses.numel()
        dynamic_min_kept = self.min_kept
        if self.min_kept_ratio > 0.0:
            dynamic_min_kept = max(dynamic_min_kept, int(self.min_kept_ratio * num_valid))
        dynamic_min_kept = min(dynamic_min_kept, num_valid)

        selected_mask = torch.zeros(num_valid, dtype=torch.bool, device=valid_losses.device)

        if self.per_class and self.num_classes > 0:

            total_ratio = self.class_kept_ratios.sum()

            for cls in range(self.num_classes):
                cls_indices = torch.nonzero(valid_targets == cls, as_tuple=False).squeeze(1)
                if cls_indices.numel() == 0:
                    continue


                per_class_kept = max(1, int(dynamic_min_kept * self.class_kept_ratios[cls] / total_ratio))

                cls_probs = valid_probs[cls_indices]
                sorted_probs, order = cls_probs.sort()
                sorted_indices = cls_indices[order]
                keep = min(sorted_indices.numel(), per_class_kept)

                if keep == 0:
                    continue

                cls_threshold = sorted_probs[min(keep - 1, sorted_probs.numel() - 1)]
                cls_selected = sorted_probs < max(self.thresh, cls_threshold)
                selected_mask[sorted_indices[cls_selected]] = True

                current = int(cls_selected.sum().item())
                if current < keep:
                    selected_mask[sorted_indices[:keep]] = True
        else:
            selected_mask |= (valid_probs < self.thresh)

        selected_count = int(selected_mask.sum().item())
        if selected_count < dynamic_min_kept:
            remaining = dynamic_min_kept - selected_count
            _, order = valid_probs.sort()
            selected_mask[order[:remaining]] = True

        selected_losses = valid_losses[selected_mask]
        if selected_losses.numel() == 0:
            selected_losses = valid_losses

        return selected_losses.mean()

    def forward(self, score, target):

        if not (isinstance(score, list) or isinstance(score, tuple)):
            score = [score]

        balance_weights = self.balance_weights
        sb_weights = self.sb_weights
        if len(balance_weights) == len(score):
            functions = [self._ce_forward] * \
                (len(balance_weights) - 1) + [self._ohem_forward]
            return sum([
                w * func(x, target)
                for (w, x, func) in zip(balance_weights, score, functions)
            ])

        elif len(score) == 1:
            return sb_weights * self._ohem_forward(score[0], target)

        else:
            raise ValueError("lengths of prediction and target are not identical!")


class FocalLoss(nn.Module):
    def __init__(self, num_classes, gamma=2.0, alpha=None,
                 ignore_index=-1, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.num_classes = num_classes
        self.gamma = gamma
        self.ignore_index = ignore_index
        self.reduction = reduction
        if alpha is None or (isinstance(alpha, (list, tuple)) and len(alpha) == 0):
            self.alpha = None
        elif isinstance(alpha, torch.Tensor):
            self.alpha = alpha.float()
        else:
            self.alpha = torch.tensor(alpha, dtype=torch.float32)

    def forward(self, logits, target):
        n, c, h, w = logits.size()
        if c != self.num_classes:
            raise ValueError(f"FocalLoss expects {self.num_classes} channels, got {c}")

        logits = logits.permute(0, 2, 3, 1).contiguous().view(-1, c)
        target = target.view(-1)
        valid_mask = target != self.ignore_index

        if not valid_mask.any():
            return logits.new_tensor(0.0)

        logits = logits[valid_mask]
        target = target[valid_mask]

        log_probs = F.log_softmax(logits, dim=1)
        probs = log_probs.exp()

        gather_indices = target.unsqueeze(1)
        log_pt = log_probs.gather(1, gather_indices).squeeze(1)
        pt = probs.gather(1, gather_indices).squeeze(1)

        if self.alpha is not None:
            alpha = self.alpha.to(logits.device)
            if alpha.numel() == self.num_classes:
                alpha_factor = alpha[target]
            else:
                alpha_factor = alpha
        else:
            alpha_factor = 1.0

        focal_factor = (1 - pt).pow(self.gamma)
        loss = -alpha_factor * focal_factor * log_pt

        if self.reduction == 'mean':
            return loss.mean()
        if self.reduction == 'sum':
            return loss.sum()
        return loss


class DiceLoss(nn.Module):
    def __init__(self, num_classes, ignore_index=-1, eps=1e-6,
                 class_weights=None, reduction='mean'):
        super(DiceLoss, self).__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.eps = eps
        if class_weights is None or (isinstance(class_weights, (list, tuple)) and len(class_weights) == 0):
            self.class_weights = None
        elif isinstance(class_weights, torch.Tensor):
            self.class_weights = class_weights.float()
        else:
            self.class_weights = torch.tensor(class_weights, dtype=torch.float32)
        self.reduction = reduction

    def forward(self, logits, target):
        n, c, h, w = logits.size()
        if c != self.num_classes:
            raise ValueError(f"DiceLoss expects {self.num_classes} channels, got {c}")

        probs = F.softmax(logits, dim=1)
        target = target.view(n, 1, h, w)

        if self.ignore_index is not None and self.ignore_index >= 0:
            valid_mask = (target != self.ignore_index).float()
            if not valid_mask.bool().any():
                return logits.new_tensor(0.0)
        else:
            valid_mask = torch.ones_like(target, dtype=torch.float32)

        target_clamped = target.clone()
        target_clamped[target_clamped == self.ignore_index] = 0

        one_hot = torch.zeros_like(probs)
        one_hot.scatter_(1, target_clamped.long(), 1)

        valid_mask = valid_mask.expand_as(one_hot)
        probs = probs * valid_mask
        one_hot = one_hot * valid_mask

        dims = (0, 2, 3)
        intersection = (probs * one_hot).sum(dim=dims)
        pred_sum = probs.sum(dim=dims)
        target_sum = one_hot.sum(dim=dims)

        dice = (2 * intersection + self.eps) / (pred_sum + target_sum + self.eps)
        loss = 1 - dice

        if self.class_weights is not None:
            weights = self.class_weights.to(loss.device)
            if weights.numel() == self.num_classes:
                loss = loss * weights
            else:
                loss = loss * weights.squeeze()

        if self.reduction == 'mean':
            return loss.mean()
        if self.reduction == 'sum':
            return loss.sum()
        return loss


class LovaszSoftmaxLoss(nn.Module):
    """Lovász-Softmax loss for optimizing class IoU."""
    def __init__(self, num_classes, ignore_index=-1, per_class=True, class_weights=None):
        super(LovaszSoftmaxLoss, self).__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.per_class = per_class
        if class_weights is not None:
            if isinstance(class_weights, (list, tuple)):
                self.class_weights = torch.tensor(class_weights, dtype=torch.float32)
            else:
                self.class_weights = class_weights
        else:
            self.class_weights = None

    def forward(self, logits, target):
        """
        Args:
            logits: (N, C, H, W) - model logits
            target: (N, H, W) - ground truth labels
        """
        n, c, h, w = logits.size()
        if c != self.num_classes:
            raise ValueError(f"LovaszSoftmaxLoss expects {self.num_classes} channels, got {c}")


        probs = F.softmax(logits, dim=1)

        # Flatten spatial dimensions
        probs = probs.permute(0, 2, 3, 1).contiguous().view(-1, c)  # (N*H*W, C)
        target = target.view(-1)  # (N*H*W,)


        if self.ignore_index is not None and self.ignore_index >= 0:
            valid_mask = target != self.ignore_index
            if not valid_mask.any():
                return logits.new_tensor(0.0)
            probs = probs[valid_mask]
            target = target[valid_mask]

        if self.per_class:

            losses = []
            for cls in range(self.num_classes):
                cls_probs = probs[:, cls]
                cls_target = (target == cls).float()
                loss = self._lovasz_hinge_flat(cls_probs, cls_target)


                if self.class_weights is not None:
                    weight = self.class_weights[cls].to(loss.device)
                    loss = loss * weight

                losses.append(loss)

            return torch.stack(losses).mean()
        else:
            # Multi-class Lovász
            return self._lovasz_softmax_flat(probs, target)

    def _lovasz_grad(self, gt_sorted):
        """
        Compute the gradient of the Lovász extension.
        Args:
            gt_sorted: sorted ground truth (0 or 1)
        Returns:
            gradient: Lovász gradient
        """
        gts = gt_sorted.sum()
        intersection = gts - gt_sorted.float().cumsum(0)
        union = gts + (1 - gt_sorted).float().cumsum(0)
        jaccard = 1.0 - intersection / (union + 1e-7)

        if len(jaccard) > 1:
            jaccard[1:] = jaccard[1:] - jaccard[:-1]

        return jaccard

    def _lovasz_hinge_flat(self, probs, labels):
        """
        Binary Lovász hinge loss
        Args:
            probs: (N,) - predicted probabilities [0, 1]
            labels: (N,) - ground truth labels (0 or 1)
        """
        if labels.sum() == 0:

            return probs.new_tensor(0.0)


        errors = (labels - probs).abs()


        errors_sorted, perm = torch.sort(errors, descending=True)
        labels_sorted = labels[perm]


        grad = self._lovasz_grad(labels_sorted)

        # Lovász loss
        loss = torch.dot(errors_sorted, grad)

        return loss

    def _lovasz_softmax_flat(self, probs, labels):
        """
        Multi-class Lovász-Softmax loss
        Args:
            probs: (N, C) - class probabilities
            labels: (N,) - ground truth labels
        """
        C = probs.size(1)
        losses = []

        for c in range(C):
            fg = (labels == c).float()  # foreground for class c
            if fg.sum() == 0:
                continue

            errors = (fg - probs[:, c]).abs()
            errors_sorted, perm = torch.sort(errors, descending=True)
            fg_sorted = fg[perm]

            grad = self._lovasz_grad(fg_sorted)
            losses.append(torch.dot(errors_sorted, grad))

        if len(losses) == 0:
            return probs.new_tensor(0.0)

        return torch.stack(losses).mean()


class CombinedSegmentationLoss(nn.Module):
    def __init__(self, base_loss, extra_losses=None):
        super(CombinedSegmentationLoss, self).__init__()
        self.base_loss = base_loss
        extras = extra_losses or []
        self.extra_losses = nn.ModuleList([module for _, module in extras])
        self.extra_weights = [float(weight) for weight, _ in extras]

    def forward(self, score, target):
        if isinstance(score, (list, tuple)):
            score_list = list(score)
        else:
            score_list = [score]

        total_loss = self.base_loss(score_list, target)
        main_score = score_list[-1]

        for weight, module in zip(self.extra_weights, self.extra_losses):
            if weight <= 0.0:
                continue
            total_loss = total_loss + weight * module(main_score, target)

        return total_loss


def build_segmentation_loss(cfg, class_weights):
    ignore_label = cfg.TRAIN.IGNORE_LABEL
    if cfg.LOSS.USE_OHEM:
        base_loss = OhemCrossEntropy(
            cfg,
            ignore_label=ignore_label,
            thres=cfg.LOSS.OHEMTHRES,
            min_kept=cfg.LOSS.OHEMKEEP,
            min_kept_ratio=getattr(cfg.LOSS, 'OHEMKEEP_RATIO', 0.0),
            per_class=getattr(cfg.LOSS, 'OHEM_PER_CLASS', False),
            class_kept_ratios=getattr(cfg.LOSS, 'OHEM_CLASS_RATIOS', None),
            weight=class_weights,
        )
    else:
        base_loss = CrossEntropy(
            cfg,
            ignore_label=ignore_label,
            weight=class_weights,
        )

    extras = []
    focal_cfg = getattr(cfg.LOSS, 'FOCAL', None)
    if focal_cfg and getattr(focal_cfg, 'ENABLED', False):
        weight = float(getattr(focal_cfg, 'WEIGHT', 0.0))
        if weight > 0.0:
            focal_loss = FocalLoss(
                num_classes=cfg.DATASET.NUM_CLASSES,
                gamma=getattr(focal_cfg, 'GAMMA', 2.0),
                alpha=getattr(focal_cfg, 'ALPHA', None),
                ignore_index=ignore_label,
                reduction=getattr(focal_cfg, 'REDUCTION', 'mean'),
            )
            extras.append((weight, focal_loss))

    dice_cfg = getattr(cfg.LOSS, 'DICE', None)
    if dice_cfg and getattr(dice_cfg, 'ENABLED', False):
        weight = float(getattr(dice_cfg, 'WEIGHT', 0.0))
        if weight > 0.0:
            dice_loss = DiceLoss(
                num_classes=cfg.DATASET.NUM_CLASSES,
                ignore_index=ignore_label,
                eps=getattr(dice_cfg, 'EPS', 1e-6),
                class_weights=getattr(dice_cfg, 'CLASS_WEIGHTS', None),
                reduction=getattr(dice_cfg, 'REDUCTION', 'mean'),
            )
            extras.append((weight, dice_loss))


    lovasz_cfg = getattr(cfg.LOSS, 'LOVASZ', None)
    if lovasz_cfg and getattr(lovasz_cfg, 'ENABLED', False):
        weight = float(getattr(lovasz_cfg, 'WEIGHT', 0.0))
        if weight > 0.0:
            lovasz_loss = LovaszSoftmaxLoss(
                num_classes=cfg.DATASET.NUM_CLASSES,
                ignore_index=ignore_label,
                per_class=getattr(lovasz_cfg, 'PER_CLASS', True),
                class_weights=getattr(lovasz_cfg, 'CLASS_WEIGHTS', None),
            )
            extras.append((weight, lovasz_loss))

    if extras:
        return CombinedSegmentationLoss(base_loss, extras)
    return base_loss


def weighted_bce(bd_pre, target):
    n, c, h, w = bd_pre.size()
    log_p = bd_pre.permute(0,2,3,1).contiguous().view(1, -1)
    target_t = target.view(1, -1)

    pos_index = (target_t == 1)
    neg_index = (target_t == 0)

    weight = torch.zeros_like(log_p)
    pos_num = pos_index.sum()
    neg_num = neg_index.sum()
    sum_num = pos_num + neg_num

    # Add epsilon to prevent division by zero and extreme weights
    eps = 1e-6
    weight[pos_index] = neg_num * 1.0 / (sum_num + eps)
    weight[neg_index] = pos_num * 1.0 / (sum_num + eps)

    # Clip weights to prevent extreme values
    weight = torch.clamp(weight, min=0.01, max=0.99)

    loss = F.binary_cross_entropy_with_logits(log_p, target_t, weight, reduction='mean')

    # Check for NaN/Inf and return safe value if detected
    if torch.isnan(loss) or torch.isinf(loss):
        print("NaN or Inf detected in BCE loss, returning zero loss")
        return torch.tensor(0.0, device=loss.device, dtype=loss.dtype)

    return loss


class BoundaryLoss(nn.Module):
    def __init__(self, coeff_bce = 20.0):
        super(BoundaryLoss, self).__init__()
        self.coeff_bce = coeff_bce

    def forward(self, bd_pre, bd_gt):

        bce_loss = self.coeff_bce * weighted_bce(bd_pre, bd_gt)
        loss = bce_loss

        return loss
