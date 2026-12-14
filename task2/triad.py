"""Triad PlainConvUNet encoder and the breast-ROI weighted pooling used for Task 2."""

import torch
from torch import nn
from torch.nn import functional as F


def load_encoder(checkpoint, device):
    from dynamic_network_architectures.building_blocks.plain_conv_encoder import PlainConvEncoder

    encoder = PlainConvEncoder(
        1, 6, [32, 64, 128, 256, 320, 320], nn.Conv3d, [3] * 6, [1, 2, 2, 2, 2, 2],
        [2] * 6, conv_bias=True, norm_op=nn.InstanceNorm3d,
        norm_op_kwargs={'eps': 1e-5, 'affine': True},
        nonlin=nn.LeakyReLU, nonlin_kwargs={'inplace': True}, return_skips=True,
    )
    weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
    weights = weights.get('state_dict', weights)
    keys = {key.removeprefix('module.'): value for key, value in weights.items()}
    state = {key.removeprefix('encoder.'): value for key, value in keys.items()
             if key.startswith('encoder.')}
    encoder.load_state_dict(state or keys)
    return encoder.to(device).eval().requires_grad_(False)


def pool_features(stages, roi):
    pooled = []
    for activation in stages:
        weight = F.adaptive_avg_pool3d(roi.to(activation), activation.shape[2:])
        pooled.append((activation * weight).sum((2, 3, 4)) / weight.sum((2, 3, 4)).clamp_min(1e-8))
    return torch.cat(pooled, dim=1)
