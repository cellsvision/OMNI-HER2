import os
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree
from torch import nn
from torch.utils.data import Dataset


def slide_groups(dataset):
    """Group patch indices by the slide name preceding the crop coordinates."""
    groups = {}
    for idx, path in enumerate(dataset.data_info.iloc[:, 0]):
        name = Path(path).name
        parts = re.split(r'\.\d+_\d+_\d+_\d+\.', name, maxsplit=1)
        if len(parts) != 2:
            raise ValueError(f'Cannot determine the slide name for {name}')
        groups.setdefault(parts[0], []).append(idx)
    return groups


class BNCalibrationImages(Dataset):
    def __init__(self, train_dataset, augmenter, patch_count, seed=0):
        paths = train_dataset.data_info.iloc[:, 0]
        slides = list(slide_groups(train_dataset).values())
        rng = np.random.default_rng(seed)
        # Take one patch from each sampled slide before taking a second patch.
        unique_count = min(patch_count, len(slides))
        indices = [rng.choice(slides[i]) for i in rng.choice(len(slides), unique_count, replace=False)]
        remaining = min(patch_count, len(paths)) - len(indices)
        if remaining:
            other = np.setdiff1d(np.arange(len(paths)), indices)
            indices.extend(rng.choice(other, remaining, replace=False))
        self.paths = paths.iloc[indices].tolist()
        self.augmenter = augmenter

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        with Image.open(self.paths[idx]) as image:
            return self.augmenter.weak_augment(image.convert('RGB'))


@contextmanager
def calibrated_batch_norm(model, loader, device):
    """Use recalibrated buffers for validation and restore training buffers afterward."""
    was_training = model.training
    model.eval()
    layers = [] if loader is None else [
        layer for layer in model.modules()
        if isinstance(layer, nn.BatchNorm2d) and layer.track_running_stats
    ]
    snapshots = [(layer.running_mean.clone(), layer.running_var.clone(),
                  layer.num_batches_tracked.clone(), layer.momentum) for layer in layers]
    try:
        if layers:
            with torch.no_grad():
                for layer in layers:
                    layer.reset_running_stats()
                    layer.train()
                seen = 0
                for images in loader:
                    seen += len(images)
                    for layer in layers:
                        layer.momentum = len(images) / seen
                    model(images.to(device, non_blocking=True))
                if not seen:
                    raise ValueError('BatchNorm calibration requires at least one training image')
            model.eval()
        yield
    finally:
        with torch.no_grad():
            for layer, (mean, variance, batches, momentum) in zip(layers, snapshots):
                layer.running_mean.copy_(mean)
                layer.running_var.copy_(variance)
                layer.num_batches_tracked.copy_(batches)
                layer.momentum = momentum
        model.train(was_training)


def matched_centers(pred, gt, radius):
    if not len(pred) or not len(gt):
        return np.zeros(len(gt), dtype=bool)
    edges = cKDTree(gt).sparse_distance_matrix(cKDTree(pred), radius, output_type='coo_matrix')
    graph = csr_matrix((np.ones(edges.nnz, dtype=np.int8), (edges.row, edges.col)),
                       shape=(len(gt), len(pred)))
    return maximum_bipartite_matching(graph, perm_type='column') >= 0


def save_weights(model, directory, name):
    """Publish a complete state dict even if writing is interrupted."""
    with tempfile.TemporaryDirectory(prefix=f'.{name}.', dir=directory) as staging:
        temporary = os.path.join(staging, name)
        torch.save(model.state_dict(), temporary)
        os.replace(temporary, os.path.join(directory, name))
