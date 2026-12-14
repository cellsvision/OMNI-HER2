import csv
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .model import IHC_DIM, MRI_DIM


@dataclass(frozen=True)
class Case:
    case_id: str
    label: int | None
    ihc: Path | None
    mri: Path | None
    controls: Path | None
    cohort: str


def read_cases(path, mode, require_labels=False):
    path = Path(path).resolve()
    cases = []
    seen = set()
    with path.open(newline='', encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            identifier = row['case_id'].strip()
            label = row.get('label', '').strip()
            label = int(label) if label else None
            if not identifier or identifier in seen:
                raise ValueError(f'Blank or duplicate case ID in {path}: {identifier!r}')
            if label not in (None, 0, 1) or (require_labels and label is None):
                raise ValueError(f'Expected a binary label for {identifier}')
            files = [path.parent / row[key] if row.get(key) else None
                     for key in ('ihc_features', 'mri_features', 'control_boxes')]
            if (mode != 'mri_only' and files[0] is None) or (mode != 'ihc_only' and files[1] is None):
                raise ValueError(f'Missing {mode} feature path for {identifier}')
            cases.append(Case(identifier, label, *files, row.get('cohort') or 'external'))
            seen.add(identifier)
    if not cases:
        raise ValueError(f'No cases in {path}')
    return cases


def control_boxes(path):
    if path is None:
        return np.empty((0, 4), np.float32)
    with Path(path).open(newline='', encoding='utf-8-sig') as stream:
        boxes = [[float(row[key]) for key in ('x1', 'y1', 'x2', 'y2')]
                 for row in csv.DictReader(stream)]
    return np.asarray(boxes, np.float32).reshape(-1, 4)


def outside_controls(positions, boxes):
    centers = (positions[:, :2] + positions[:, 2:]) / 2
    keep = np.ones(len(positions), dtype=bool)
    for box in boxes:
        keep &= ~((centers >= box[:2]) & (centers <= box[2:])).all(axis=1)
    return keep


def load_ihc(path, controls=None, cap=None, dropout=0.0):
    if Path(path).suffix == '.conch':
        with Path(path).open('rb') as stream:
            data = pickle.load(stream)
        values = np.asarray(data['feature_list_pool'], dtype=np.float32)
        positions = np.asarray(data['positions'])
    else:
        with np.load(path, allow_pickle=False) as data:
            values = data['feature_list_pool'].astype(np.float32)
            positions = data['positions']
    if (values.ndim != 2 or values.shape[1] != IHC_DIM or positions.shape != (len(values), 4)
            or not np.isfinite(values).all() or not np.isfinite(positions).all()
            or (positions[:, 2:] <= positions[:, :2]).any()):
        raise ValueError(f'Invalid pathology features or patch coordinates in {path}')
    indices = np.flatnonzero(outside_controls(positions, control_boxes(controls)))
    if not len(indices):
        raise ValueError(f'No pathology patches after control-region filtering in {path}')
    if dropout and len(indices) > 20:
        count = max(20, int(len(indices) * (1 - dropout)))
        indices = np.sort(np.random.choice(indices, count, replace=False))
    if cap and len(indices) > cap:
        indices = indices[np.linspace(0, len(indices) - 1, cap, dtype=int)]
    return values[indices], positions[indices]


def load_mri(path):
    if Path(path).suffix == '.pt':
        entry = torch.load(path, map_location='cpu', weights_only=True)
        features = entry['feature'] if isinstance(entry, dict) else entry
        features = np.asarray(features, dtype=np.float32)
    else:
        with np.load(path, allow_pickle=False) as data:
            features = data['feature'].astype(np.float32)
    if features.shape != (MRI_DIM,) or not np.isfinite(features).all():
        raise ValueError(f'Expected a finite {MRI_DIM}-element Triad vector in {path}')
    return features


class FeatureDataset(Dataset):
    def __init__(self, cases, mode, cap, stats=None, dropout=0.0):
        self.cases = cases
        self.mode = mode
        self.cap = cap
        self.stats = stats
        self.dropout = dropout

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, index):
        case = self.cases[index]
        ihc = mri = None
        if self.mode != 'mri_only':
            ihc, _ = load_ihc(case.ihc, case.controls, self.cap, self.dropout)
        if self.mode != 'ihc_only':
            mri = load_mri(case.mri)
            mean, std = self.stats
            mri = (mri - mean) / std
        return ihc, mri, float('nan') if case.label is None else case.label


def collate(batch):
    bags, vectors, labels = zip(*batch)
    ihc = mask = mri = None
    if bags[0] is not None:
        lengths = torch.tensor([len(bag) for bag in bags])
        ihc = torch.nn.utils.rnn.pad_sequence([torch.from_numpy(bag) for bag in bags],
                                             batch_first=True)
        mask = torch.arange(ihc.shape[1])[None, :] < lengths[:, None]
    if vectors[0] is not None:
        mri = torch.from_numpy(np.stack(vectors))
    return ihc, mask, mri, torch.tensor(labels, dtype=torch.float32)


def move_batch(batch, device):
    return tuple(tensor.to(device) if tensor is not None else None for tensor in batch)
