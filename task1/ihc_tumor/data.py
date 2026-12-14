import csv
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .augment import Augmentations, boundaries


MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def normalize(image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return ((rgb - MEAN) / STD).transpose(2, 0, 1)


def read_mask(path):
    with Image.open(path) as image:
        mask = np.asarray(image)
    if mask.ndim != 2 or not np.issubdtype(mask.dtype, np.integer):
        raise ValueError(f'Expected a single-channel class-ID mask at {path}')
    return mask


class TumorPatches(Augmentations, Dataset):
    def __init__(self, manifest, cfg, training):
        manifest = Path(manifest)
        root = Path(cfg.DATASET.ROOT) if cfg.DATASET.ROOT else manifest.resolve().parent
        with manifest.open(newline='', encoding='utf-8-sig') as stream:
            self.files = [(root / row['image_path'], root / row['anno_path'])
                          for row in csv.DictReader(stream)]
        if not self.files:
            raise ValueError(f'No samples in {manifest}')

        self.training = training
        self.settings = cfg.TRAIN
        self.size = tuple(cfg.TRAIN.IMAGE_SIZE if training else cfg.TEST.IMAGE_SIZE)
        self.ignore_label = cfg.TRAIN.IGNORE_LABEL
        self.num_classes = cfg.DATASET.NUM_CLASSES
        self.color_jitter_cfg = {key.lower(): value for key, value in cfg.TRAIN.COLOR_JITTER.items()}
        if training:
            self._compute_statistics()

    def _read_label(self, path):
        label = read_mask(path)
        invalid = ((label < 0) | (label >= self.num_classes)) & (label != self.ignore_label)
        if invalid.any():
            raise ValueError(f'Unexpected class IDs in {path}: {np.unique(label[invalid])}')
        return label.astype(np.uint8)

    def _compute_statistics(self):
        counts = np.array([
            np.bincount((label := self._read_label(path))[label != self.ignore_label],
                        minlength=self.num_classes)
            for _, path in self.files
        ])
        totals = counts.sum(axis=0)
        if not totals.sum():
            raise ValueError('Training masks contain no labeled pixels')
        self.class_frequencies = totals / totals.sum()

        # Effective-number weights based on the number of patches containing each class.
        occurrences = (counts > 0).sum(axis=0)
        weights = np.divide(1 - 0.9999, 1 - 0.9999 ** occurrences,
                            out=np.zeros(self.num_classes), where=occurrences > 0)
        self.class_weights = torch.tensor(weights * self.num_classes / weights.sum(), dtype=torch.float32)

        ratios = counts / (counts.sum(axis=1, keepdims=True) + 1e-7)
        sampling = (np.where(ratios > 0.01, ratios, 0) / (self.class_frequencies + 1e-7)).sum(axis=1)
        self.sample_weights = np.where(sampling > 0, sampling, 1.0)
        self.copy_paste_prob = self.settings.COPY_PASTE.PROB
        targets = self.settings.COPY_PASTE.TARGET_CLASSES
        self.copy_paste_targets = [int(self.class_frequencies[1:].argmin()) + 1] if targets is None else targets

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        image_path, mask_path = self.files[index]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f'Could not read {image_path}')
        label = self._read_label(mask_path)
        if image.shape[:2] != label.shape:
            raise ValueError(f'Image and mask dimensions differ for {image_path}')
        if not self.training or self.settings.RESIZE_TO_CROP:
            image = cv2.resize(image, self.size, interpolation=cv2.INTER_LINEAR)
            label = cv2.resize(label, self.size, interpolation=cv2.INTER_NEAREST)
        elif image.shape[:2] != self.size[::-1]:
            raise ValueError(f'{image_path} must match TRAIN.IMAGE_SIZE or enable RESIZE_TO_CROP')

        if self.training:
            image = self._apply_color_jitter(image)
        image = normalize(image)
        edge = boundaries(label)

        if self.training:
            cfg = self.settings
            if cfg.FLIP and np.random.rand() < 0.5:
                image, label, edge = image[:, :, ::-1], label[:, ::-1], edge[:, ::-1]
            if cfg.VERTICAL_FLIP and np.random.rand() < 0.5:
                image, label, edge = image[:, ::-1, :], label[::-1, :], edge[::-1, :]
            if cfg.COPY_PASTE.ENABLED and random.random() < self.copy_paste_prob:
                image, label, edge = self.copy_paste_augmentation(
                    image.copy(), label.copy(), edge, self.copy_paste_targets, self.class_frequencies
                )
            if cfg.RANDOM_ROTATE and random.random() < 0.5:
                image, label, edge = self.random_rotate_image(image, label, edge, cfg.ROTATE_DEGREE)
            if cfg.RANDOM_SCALE and random.random() < 0.5:
                image, label, edge = self.random_scale_image(image, label, edge, cfg.SCALE_RANGE)

        return image.copy(), label.astype(np.int64), edge.astype(np.float32)
