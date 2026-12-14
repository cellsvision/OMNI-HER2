import pickle
import random
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import Dataset


LABELS = ('negative', 'positive1', 'positive2', 'positive3')


class NumpyCompatUnpickler(pickle.Unpickler):
    """Load NumPy 2.x pickles in environments that still use NumPy 1.x."""

    def find_class(self, module, name):
        if module == 'numpy._core':
            module = 'numpy.core'
        elif module.startswith('numpy._core.'):
            module = 'numpy.core.' + module[len('numpy._core.'):]
        return super().find_class(module, name)


def load_pkl(pkl_path):
    with open(pkl_path, 'rb') as f:
        return NumpyCompatUnpickler(f).load()


def fidt_generate(img_size, points, threshold=1e-2):
    """Build a focal inverse distance transform heatmap from (x, y) centers."""
    distance_input = np.full((img_size, img_size), 255, dtype=np.uint8)
    valid = ((points >= 0) & (points < img_size)).all(axis=1)
    x, y = points[valid].T
    distance_input[np.maximum(y, 1), np.maximum(x, 1)] = 0
    if not valid.any():
        return np.zeros((1, img_size, img_size), dtype=np.float32)

    distance_map = cv2.distanceTransform(distance_input, cv2.DIST_L2, 0)
    with np.errstate(over="ignore"):
        distance_map = 1 / (1 + np.power(distance_map, 0.02 * distance_map + 0.75))
    distance_map[distance_map < threshold] = 0

    return np.expand_dims(distance_map, axis=0)


class LabeledDataset(Dataset):
    def __init__(self, csv_path, augmenter, img_size=1024, target_label=None, rotate_ratio=0.6, train=True):
        # Annotation CSVs may be saved as GBK/GB18030 on some machines.
        # Keep UTF-8 as the preferred encoding, then retry with GB18030 so
        # non-ASCII paths/metadata do not prevent training from starting.
        try:
            self.data_info = pd.read_csv(csv_path, encoding="utf-8-sig")
        except UnicodeDecodeError:
            self.data_info = pd.read_csv(csv_path, encoding="gb18030")
        if self.data_info.empty:
            raise ValueError(f'No patches in {csv_path}')
        for column in self.data_info.columns[:2]:
            self.data_info[column] = self.data_info[column].map(
                lambda value: str(Path(csv_path).resolve().parent / value)
            )
        self.augmenter = augmenter
        self.img_size = img_size
        self.target_label = target_label
        self.rotate_ratio = rotate_ratio
        self.train = train

    def __len__(self):
        return self.data_info.shape[0]

    def __getitem__(self, idx):
        img_path, anno_path = self.data_info.iloc[idx, :2]
        with Image.open(img_path) as source:
            img = source.convert('RGB')
        if img.size != (self.img_size, self.img_size):
            raise ValueError(f'{img_path} must be {self.img_size} × {self.img_size} pixels')

        anno = load_pkl(anno_path)
        label_dict = {k: np.asarray(anno[k]).reshape(-1, 2).astype(np.int32)
                      for k in self.target_label}

        mask = []
        for target in self.target_label:
            mask.append(fidt_generate(self.img_size, label_dict[target]))
        mask = np.vstack(mask)

        mask = torch.Tensor(mask).float()

        if random.random() < self.rotate_ratio and self.train:
            angle = random.uniform(-30, 30)
            img_tensor = TF.to_tensor(img)
            img_tensor = TF.rotate(img_tensor, angle, fill=0)
            mask = TF.rotate(mask, angle, fill=0)
            img = TF.to_pil_image(img_tensor)
        img = self.augmenter.weak_augment(img)

        return img, mask


class SDataAugmenter:
    # Used for Training
    def __init__(self):
        self.weak_transforms = A.Compose([
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0, p=0.5),
            A.GaussianBlur(sigma_limit=(0.1, 1.0), p=0.3),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])

    def weak_augment(self, image):
        return self.weak_transforms(image=np.array(image))['image']


class VDataAugmenter:
    # Used for Validation
    def __init__(self):
        self.weak_transforms = A.Compose([
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])

    def weak_augment(self, image):
        return self.weak_transforms(image=np.array(image))['image']
