import argparse
import os
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW, lr_scheduler
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from .data import LABELS, LabeledDataset, SDataAugmenter, VDataAugmenter, load_pkl
from .loss import HeatmapFocalLoss
from .model import HER2CSRNet, load_weights
from .peaks import get_local_maxima
from .validation import (
    BNCalibrationImages, calibrated_batch_norm, matched_centers,
    save_weights, slide_groups,
)


def parse_args():
    parser = argparse.ArgumentParser(description='Train the IHC HER2 cell detector.')
    parser.add_argument('--train-csv', required=True)
    parser.add_argument('--val-csv', required=True)
    parser.add_argument('--checkpoints', type=Path, default=Path('runs/ihc_her2'))
    parser.add_argument('--init-checkpoint', type=Path)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--img-size', type=int, default=1024)
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--lr-milestones', type=int, nargs='*', default=[150])
    parser.add_argument('--checkpoint-interval', type=int, default=5)
    parser.add_argument('--bn-calibration-patches', type=int, default=128)
    parser.add_argument('--bn-calibration-batch-size', type=int, default=4)
    parser.add_argument('--val-disjoint-slides', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--val-peak-threshold', type=float, default=0.25)
    parser.add_argument('--val-match-radius', type=float, default=5)
    args = parser.parse_args()
    if args.img_size < 32 or args.img_size % 16:
        parser.error('--img-size must be a multiple of 16 and at least 32')
    return args


def build_model(cfg):
    model = HER2CSRNet(out_ch=len(LABELS))
    if cfg.init_checkpoint:
        load_weights(model, cfg.init_checkpoint)
    return model


def restrict_validation_to_unseen_slides(train_dataset, val_dataset):
    train_slides = slide_groups(train_dataset)
    val_slides = slide_groups(val_dataset)
    keep = sorted(idx for slide, indices in val_slides.items()
                  if slide not in train_slides for idx in indices)
    if not keep:
        raise ValueError('No validation patches on unseen slides; provide a slide-disjoint validation CSV')
    print(f'Validation uses {len(keep)}/{len(val_dataset)} patches from '
          f'{len(val_slides.keys() - train_slides.keys())} unseen slides')
    val_dataset.data_info = val_dataset.data_info.iloc[keep].reset_index(drop=True)


def read_validation_centers(dataset):
    annotations = []
    for path in dataset.data_info.iloc[:, 1]:
        annotation = load_pkl(path)
        # The PKL stores (x, y); prediction peaks are returned as (row, column).
        annotations.append([
            np.asarray(annotation[label]).reshape(-1, 2)[:, ::-1]
            for label in dataset.target_label
        ])
    return annotations


@torch.no_grad()
def validate(model, val_loader, annotations, loss_fn, cfg, device):
    loss_sum = 0.0
    total_tp = np.zeros(len(LABELS), dtype=np.int64)
    total_pred = np.zeros_like(total_tp)
    total_gt = np.zeros_like(total_tp)

    for i, (images, targets) in enumerate(tqdm(val_loader, desc='Validating')):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        prediction = model(images)
        loss_sum += loss_fn(prediction, targets).item()
        shape = prediction.shape[-2:]
        for c, annotation in enumerate(annotations[i]):
            valid = ((annotation >= 0) & (annotation < np.asarray(shape))).all(axis=1)
            gt = annotation[valid].astype(np.int32)
            pred = get_local_maxima(prediction[0, c], threshold=cfg.val_peak_threshold)
            matched = matched_centers(pred, gt, cfg.val_match_radius)
            total_tp[c] += matched.sum()
            total_pred[c] += len(pred)
            total_gt[c] += len(gt)

    precision = total_tp / np.maximum(total_pred, 1)
    recall = total_tp / np.maximum(total_gt, 1)
    f1 = 2 * total_tp / np.maximum(total_gt + total_pred, 1)
    if not total_gt.any():
        raise ValueError('The validation set has no in-frame annotations')
    return {
        'loss': loss_sum / len(val_loader),
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'macro_f1': float(f1.mean()),
    }


def main():
    cfg = parse_args()
    cfg.checkpoints.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(os.path.join(cfg.checkpoints, 'log'))
    device = torch.device(cfg.device)
    model = build_model(cfg).to(device)
    train_model = torch.nn.DataParallel(model) if device == torch.device("cuda") and torch.cuda.device_count() > 1 else model

    loss_fn = HeatmapFocalLoss()
    optimizer = AdamW(train_model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    scheduler = lr_scheduler.MultiStepLR(optimizer, milestones=cfg.lr_milestones, gamma=0.1)

    train_dataset = LabeledDataset(cfg.train_csv, SDataAugmenter(), img_size=cfg.img_size, target_label=LABELS)
    train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=cfg.workers, pin_memory=device.type == "cuda")
    eval_augmenter = VDataAugmenter()
    val_dataset = LabeledDataset(cfg.val_csv, eval_augmenter, img_size=cfg.img_size, target_label=LABELS, train=False)
    if cfg.val_disjoint_slides:
        restrict_validation_to_unseen_slides(train_dataset, val_dataset)
    validation_centers = read_validation_centers(val_dataset)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=min(cfg.workers, 4), pin_memory=device.type == "cuda")

    calibration_loader = None
    if cfg.bn_calibration_patches > 0:
        calibration_data = BNCalibrationImages(train_dataset, eval_augmenter, cfg.bn_calibration_patches)
        calibration_loader = DataLoader(calibration_data, batch_size=cfg.bn_calibration_batch_size,
                                        shuffle=False, num_workers=min(cfg.workers, 4), pin_memory=device.type == "cuda")
        print(f'BatchNorm calibration uses {len(calibration_data)} unaugmented training patches')

    best_f1, best_f1_epoch = -1.0, None

    for epoch in range(1, cfg.epochs + 1):
        train_model.train()
        train_loss_sum = 0.0
        for images, targets in tqdm(train_loader, desc=f'Training Epoch {epoch}'):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad()
            loss = loss_fn(train_model(images), targets)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item()
        train_loss = train_loss_sum / len(train_loader)
        writer.add_scalar('Train/Loss', train_loss, epoch)
        writer.add_scalar('Train/LR', optimizer.param_groups[0]['lr'], epoch)
        scheduler.step()

        # Calibrate on a single replica so all calibration batches update the saved buffers.
        with calibrated_batch_norm(model, calibration_loader, device):
            stats = validate(model, val_loader, validation_centers, loss_fn, cfg, device)
            writer.add_scalar('Val/Loss', stats['loss'], epoch)
            writer.add_scalar('Val/Macro_F1', stats['macro_f1'], epoch)
            print(f'Epoch {epoch} | Train loss {train_loss:.4f} | Val loss {stats["loss"]:.4f} '
                  f'| Macro F1 {stats["macro_f1"]:.4f}')
            for c, label in enumerate(LABELS):
                for metric in ('precision', 'recall', 'f1'):
                    writer.add_scalar(f'Val_Class_{metric.upper()}/{label}', stats[metric][c], epoch)
                print(f'  {label} | Precision {stats["precision"][c]:.4f} '
                      f'| Recall {stats["recall"][c]:.4f} | F1 {stats["f1"][c]:.4f}')

            if stats['macro_f1'] > best_f1:
                save_weights(model, cfg.checkpoints, 'best_macro_f1.pth')
                best_f1, best_f1_epoch = stats['macro_f1'], epoch
                print(f'New best_macro_f1.pth at epoch {epoch}')

            if epoch % cfg.checkpoint_interval == 0 or epoch == cfg.epochs:
                save_weights(model, cfg.checkpoints, f'epoch_{epoch}.pth')
            save_weights(model, cfg.checkpoints, 'latest.pth')

        writer.flush()

    print(f'Best Macro F1 {best_f1:.4f} at epoch {best_f1_epoch}')
    writer.close()


if __name__ == "__main__":
    main()
