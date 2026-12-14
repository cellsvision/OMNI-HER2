import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from .config import DEFAULT_CONFIG, read_config
from .data import TumorPatches
from .loss import BoundaryLoss, build_segmentation_loss
from .model import build_model, load_weights


def train_losses(model, images, labels, edges, semantic_loss, boundary_loss, cfg):
    aux, main, boundary = (
        F.interpolate(output, size=labels.shape[-2:], mode='bilinear',
                      align_corners=cfg.MODEL.ALIGN_CORNERS)
        for output in model(images)
    )
    boundary_labels = labels.masked_fill(boundary[:, 0].sigmoid() <= 0.8, cfg.TRAIN.IGNORE_LABEL)
    base_loss = getattr(semantic_loss, 'base_loss', semantic_loss)
    loss = (semantic_loss([aux, main], labels) + boundary_loss(boundary, edges)
            + base_loss(main, boundary_labels))
    return loss, main


def run_epoch(model, loader, semantic_loss, boundary_loss, cfg, device, optimizer=None, epoch=0):
    training = optimizer is not None
    model.train(training)
    classes = cfg.DATASET.NUM_CLASSES
    confusion = torch.zeros((classes, classes), dtype=torch.int64, device=device)
    loss_sum = 0.0
    samples = 0
    with torch.set_grad_enabled(training):
        for step, (images, labels, edges) in enumerate(tqdm(loader, desc='Train' if training else 'Validate')):
            images, labels, edges = (tensor.to(device, non_blocking=True) for tensor in (images, labels, edges))
            loss, logits = train_losses(model, images, labels, edges, semantic_loss, boundary_loss, cfg)
            if not torch.isfinite(loss):
                raise FloatingPointError('PIDNet produced a non-finite loss')
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                optimizer.step()
                iteration = epoch * len(loader) + step
                total = cfg.TRAIN.END_EPOCH * len(loader)
                factor = iteration / 500 if iteration < 500 else (1 - iteration / total) ** 0.9
                optimizer.param_groups[0]['lr'] = cfg.TRAIN.LR * factor
            else:
                valid = labels != cfg.TRAIN.IGNORE_LABEL
                encoded = classes * labels[valid] + logits.argmax(dim=1)[valid]
                confusion += torch.bincount(encoded, minlength=classes ** 2).reshape(classes, classes)
            samples += len(images)
            loss_sum += loss.item() * len(images)

    hits = confusion.diag()
    union = confusion.sum(0) + confusion.sum(1) - hits
    iou = (hits / union.clamp_min(1)).cpu().numpy()
    return loss_sum / samples, iou


def build_loaders(args, cfg, device):
    train = TumorPatches(args.train_csv, cfg, training=True)
    val = TumorPatches(args.val_csv, cfg, training=False)
    sampler = None
    if cfg.TRAIN.BALANCED_SAMPLING:
        sampler = WeightedRandomSampler(train.sample_weights, len(train), replacement=True)
    kwargs = dict(num_workers=cfg.WORKERS, pin_memory=device.type == 'cuda',
                  persistent_workers=cfg.WORKERS > 0)
    train_loader = DataLoader(train, batch_size=cfg.TRAIN.BATCH_SIZE, sampler=sampler,
                              shuffle=cfg.TRAIN.SHUFFLE and sampler is None, drop_last=True, **kwargs)
    if not len(train_loader):
        raise ValueError('TRAIN.BATCH_SIZE exceeds the number of training patches')
    val_loader = DataLoader(val, batch_size=cfg.TEST.BATCH_SIZE, **kwargs)
    return train, train_loader, val_loader


def configure_losses(cfg, dataset, device):
    weights = dataset.class_weights.tolist()
    for loss_cfg, key in ((cfg.LOSS.FOCAL, 'ALPHA'), (cfg.LOSS.DICE, 'CLASS_WEIGHTS'),
                          (cfg.LOSS.LOVASZ, 'CLASS_WEIGHTS')):
        if loss_cfg[key] is None:
            loss_cfg[key] = weights
    if cfg.LOSS.OHEM_CLASS_RATIOS is None:
        ratios = 1 / (dataset.class_frequencies + 1e-7)
        cfg.LOSS.OHEM_CLASS_RATIOS = (ratios / ratios.mean()).tolist()
    return build_segmentation_loss(cfg, dataset.class_weights).to(device), BoundaryLoss().to(device)


def save_checkpoint(state, path):
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description='Train PIDNet for IHC tumor region segmentation.')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--train-csv', type=Path, required=True)
    parser.add_argument('--val-csv', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('runs/ihc_tumor'))
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument('--init-checkpoint', type=Path)
    weights.add_argument('--resume', type=Path)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    cfg = read_config(args.config)
    device = torch.device(args.device)
    torch.backends.cudnn.enabled = cfg.CUDNN.ENABLED
    torch.backends.cudnn.benchmark = cfg.CUDNN.BENCHMARK
    torch.backends.cudnn.deterministic = cfg.CUDNN.DETERMINISTIC
    for size in (cfg.TRAIN.IMAGE_SIZE, cfg.TEST.IMAGE_SIZE):
        if min(size) < 32 or any(value % 8 for value in size):
            parser.error('Configured image dimensions must be multiples of eight and at least 32')
    dataset, train_loader, val_loader = build_loaders(args, cfg, device)
    model = build_model(cfg.DATASET.NUM_CLASSES).to(device)
    semantic_loss, boundary_loss = configure_losses(cfg, dataset, device)
    optimizer = torch.optim.SGD(model.parameters(), lr=cfg.TRAIN.LR, momentum=cfg.TRAIN.MOMENTUM,
                                weight_decay=cfg.TRAIN.WD, nesterov=cfg.TRAIN.NESTEROV)
    start_epoch, best = 0, -1.0
    if args.init_checkpoint or args.resume:
        checkpoint = load_weights(model, args.resume or args.init_checkpoint)
        if args.resume:
            optimizer.load_state_dict(checkpoint['optimizer'])
            start_epoch, best = checkpoint['epoch'], checkpoint['best_mIoU']

    args.output.mkdir(parents=True, exist_ok=True)
    with SummaryWriter(args.output / 'log') as writer:
        for epoch in range(start_epoch, cfg.TRAIN.END_EPOCH):
            train_loss, _ = run_epoch(model, train_loader, semantic_loss, boundary_loss,
                                      cfg, device, optimizer, epoch)
            val_loss, iou = run_epoch(model, val_loader, semantic_loss, boundary_loss, cfg, device)
            mean_iou = float(np.mean(iou))
            writer.add_scalar('Train/Loss', train_loss, epoch + 1)
            writer.add_scalar('Val/Loss', val_loss, epoch + 1)
            writer.add_scalar('Val/mIoU', mean_iou, epoch + 1)
            print(f'Epoch {epoch + 1} | Train loss {train_loss:.4f} | Val loss {val_loss:.4f} '
                  f'| mIoU {mean_iou:.4f} | Class IoU {iou}')
            state = model.state_dict()
            if mean_iou > best:
                best = mean_iou
                save_checkpoint(state, args.output / 'best.pt')
            save_checkpoint({'epoch': epoch + 1, 'best_mIoU': best,
                             'state_dict': state, 'optimizer': optimizer.state_dict()},
                            args.output / 'checkpoint.pth.tar')


if __name__ == '__main__':
    main()
