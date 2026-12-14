import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from .model import HER2FusionModel, MRI_DIM


def save_checkpoint(bundle, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            torch.save(bundle, stream)
            stream.flush()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def load_checkpoint(path, device, mode=None, fusion_method='gated', mri_stats=None, threshold=None, cap=None):
    bundle = torch.load(path, map_location='cpu', weights_only=True)
    if 'model_state' in bundle:
        settings = bundle['model_args']
        if mode and settings['mode'] != mode:
            raise ValueError('Requested mode differs from checkpoint mode')
        model = HER2FusionModel(**settings)
        weights = bundle['model_state']
    else:
        if mode is None:
            raise ValueError('A plain state dict requires --mode')
        model = HER2FusionModel(mode=mode, fusion_method=fusion_method)
        weights = bundle.get('state_dict', bundle)
        bundle = {}
    model.load_state_dict({key.removeprefix('module.'): value for key, value in weights.items()})
    model.to(device).eval()
    stats = None
    if model.mode != 'ihc_only':
        if 'mean' in bundle and 'std' in bundle:
            stats = tuple(np.asarray(bundle[key], dtype=np.float32) for key in ('mean', 'std'))
        elif mri_stats:
            with np.load(mri_stats, allow_pickle=False) as data:
                stats = tuple(data[key].astype(np.float32) for key in ('mean', 'std'))
        if (stats is None or any(x.shape != (MRI_DIM,) or not np.isfinite(x).all() for x in stats)
                or (stats[1] <= 0).any()):
            raise ValueError('MRI models require finite training-set mean and positive standard deviation')
    cutoff = float(bundle.get('validation_threshold', 0.5) if threshold is None else threshold)
    patch_cap = int(bundle.get('ihc_max_patches', 1024) if cap is None else cap)
    if not 0 <= cutoff <= 1 or patch_cap < 1:
        raise ValueError('Expected a probability threshold and positive patch cap')
    return model, stats, cutoff, patch_cap
