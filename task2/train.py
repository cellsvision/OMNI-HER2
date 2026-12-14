import argparse
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .checkpoint import save_checkpoint
from .data import FeatureDataset, collate, load_mri, move_batch, read_cases
from .evaluate import predict, youden_threshold
from .model import HER2FusionModel, MODES


def train(args, mode):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    training = read_cases(args.train, mode, require_labels=True)
    validation = read_cases(args.val, mode, require_labels=True)
    overlap = {case.case_id for case in training} & {case.case_id for case in validation}
    if overlap:
        raise ValueError('Training and validation case IDs overlap')
    if any({case.label for case in cases} != {0, 1} for cases in (training, validation)):
        raise ValueError('Training and validation each require both FISH classes')

    stats = None
    if mode != 'ihc_only':
        vectors = np.stack([load_mri(case.mri) for case in training])
        std = vectors.std(axis=0)
        stats = vectors.mean(axis=0), np.where(std < 1e-8, 1., std)
    train_ds = FeatureDataset(training, mode, args.max_patches, stats, args.ihc_dropout)
    val_ds = FeatureDataset(validation, mode, args.max_patches, stats)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, collate_fn=collate)

    settings = {
        'mode': mode, 'mri_encoder': 'triad', 'fusion_method': args.fusion_method,
        'branch_dropout': args.branch_dropout, 'fusion_dropout': args.fusion_dropout,
    }
    model = HER2FusionModel(**settings).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    positive_count = sum(case.label for case in training)
    positive_weight = torch.tensor((len(training) - positive_count) / positive_count, device=args.device)
    best_auc, stale = -1., 0
    output = args.output / mode / 'best_model.pt'
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.
        for batch in train_dl:
            ihc, mask, mri, y = move_batch(batch, args.device)
            y_smooth = y * (1 - args.label_smoothing) + 0.5 * args.label_smoothing
            loss = F.binary_cross_entropy_with_logits(model(ihc, mask, mri), y_smooth, pos_weight=positive_weight)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(y)
        schedule.step()
        labels, probabilities = predict(model, val_dl, args.device)
        auc = float(roc_auc_score(labels, probabilities))
        print(f'{mode} epoch {epoch} | Loss {loss_sum / len(training):.5f} | Validation AUC {auc:.5f}', flush=True)
        if auc > best_auc:
            best_auc, stale = auc, 0
            bundle = {
                'model_args': settings, 'model_state': model.state_dict(), 'best_epoch': epoch,
                'best_val_auc': auc, 'validation_threshold': youden_threshold(labels, probabilities),
                'ihc_max_patches': args.max_patches,
            }
            if stats is not None:
                bundle.update(mean=torch.from_numpy(stats[0]), std=torch.from_numpy(stats[1]))
            save_checkpoint(bundle, output)
        else:
            stale += 1
            if stale >= args.patience:
                break
    print(f'Saved {mode} best validation AUC {best_auc:.5f} to {output}')


def main():
    parser = argparse.ArgumentParser(description='Train IHC-only, MRI-only, and IHC/MRI fusion FISH classifiers.')
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--val', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('runs/task2'))
    parser.add_argument('--mode', choices=(*MODES, 'all'), default='all')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--seed', type=int, default=102)
    parser.add_argument('--lr', type=float, default=.001)
    parser.add_argument('--weight-decay', type=float, default=.05)
    parser.add_argument('--label-smoothing', type=float, default=.05)
    parser.add_argument('--branch-dropout', type=float, default=.1)
    parser.add_argument('--fusion-dropout', type=float, default=.5)
    parser.add_argument('--ihc-dropout', type=float, default=.3)
    parser.add_argument('--max-patches', type=int, default=1024)
    parser.add_argument('--fusion-method', choices=('gated', 'concat', 'sa', 'bilinear', 'film'), default='gated')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if (min(args.epochs, args.patience, args.batch_size, args.max_patches) < 1
            or args.lr <= 0 or args.weight_decay < 0
            or any(not 0 <= v < 1 for v in (args.label_smoothing, args.ihc_dropout,
                                              args.branch_dropout, args.fusion_dropout))):
        parser.error('Invalid training hyperparameters')
    for mode in MODES if args.mode == 'all' else (args.mode,):
        train(args, mode)


if __name__ == '__main__':
    main()
