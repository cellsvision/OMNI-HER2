import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader

from .checkpoint import load_checkpoint
from .data import FeatureDataset, collate, move_batch, read_cases
from .model import MODES


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    labels, probabilities = [], []
    for batch in loader:
        ihc, mask, mri, y = move_batch(batch, device)
        probabilities.append(model(ihc, mask, mri).sigmoid().cpu().numpy())
        labels.append(y.cpu().numpy())
    scores = np.concatenate(probabilities)
    if not np.isfinite(scores).all():
        raise ValueError('Model produced non-finite probabilities')
    return np.concatenate(labels), scores


def youden_threshold(labels, probabilities):
    fpr, tpr, thresholds = roc_curve(labels, probabilities)
    finite = np.isfinite(thresholds) & (thresholds <= 1)
    return float(thresholds[finite][np.argmax((tpr - fpr)[finite])])


def metrics(labels, probabilities, threshold):
    def ratio(num, denom):
        return float(num / denom) if denom else None

    classes = len(np.unique(labels))
    pred = probabilities >= threshold
    positives = labels == 1
    tp, tn = int((pred & positives).sum()), int((~pred & ~positives).sum())
    fp, fn = int((pred & ~positives).sum()), int((~pred & positives).sum())
    return {
        'n': len(labels), 'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn,
        'auc': float(roc_auc_score(labels, probabilities)) if classes == 2 else None,
        'average_precision': float(average_precision_score(labels, probabilities)) if classes == 2 else None,
        'accuracy': ratio(tp + tn, len(labels)),
        'sensitivity': ratio(tp, tp + fn), 'specificity': ratio(tn, tn + fp),
        'ppv': ratio(tp, tp + fp), 'npv': ratio(tn, tn + fn),
        'f1': ratio(2 * tp, 2 * tp + fp + fn),
    }


def report(labels, probabilities, threshold, replicates, seed):
    result = metrics(labels, probabilities, threshold)
    samples = {key: [] for key in ('auc', 'average_precision', 'accuracy', 'sensitivity',
                                   'specificity', 'ppv', 'npv', 'f1')}
    if replicates and result['auc'] is not None:
        rng = np.random.default_rng(seed)
        for _ in range(replicates):
            indices = rng.integers(0, len(labels), len(labels))
            if len(np.unique(labels[indices])) < 2:
                continue
            trial = metrics(labels[indices], probabilities[indices], threshold)
            for key, values in samples.items():
                if trial[key] is not None:
                    values.append(trial[key])
    result['ci95'] = {key: np.percentile(values, [2.5, 97.5]).tolist() if values else None
                      for key, values in samples.items()}
    return result


def add_checkpoint_args(parser):
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--mode', choices=MODES, help='Required for a legacy plain state dict')
    parser.add_argument('--fusion-method', default='gated', choices=('gated', 'concat', 'sa', 'bilinear', 'film'))
    parser.add_argument('--mri-stats', type=Path, help='Training mean and std NPZ for legacy weights')
    parser.add_argument('--threshold', type=float, help='Override the checkpoint validation threshold')
    parser.add_argument('--max-patches', type=int, help='Override the checkpoint pathology bag cap')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')


def model_for_args(args):
    return load_checkpoint(args.checkpoint, args.device, args.mode, args.fusion_method,
                           args.mri_stats, args.threshold, args.max_patches)


def main():
    parser = argparse.ArgumentParser(description='Predict FISH status and evaluate a locked external cohort.')
    add_checkpoint_args(parser)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--bootstrap', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.batch_size < 1 or args.bootstrap < 0:
        parser.error('Batch size must be positive and bootstrap replicates nonnegative')
    model, stats, cutoff, cap = model_for_args(args)
    cases = read_cases(args.manifest, model.mode)
    dataset = FeatureDataset(cases, model.mode, cap, stats)
    loader = DataLoader(dataset, batch_size=args.batch_size, collate_fn=collate)
    labels, probabilities = predict(model, loader, args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'predictions.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('case_id', 'cohort', 'label', 'fish_positive_probability', 'predicted_label'))
        for case, p in zip(cases, probabilities):
            writer.writerow((case.case_id, case.cohort, case.label, float(p), int(p >= cutoff)))
    cohorts = np.array([case.cohort for case in cases])
    labeled = np.isfinite(labels)
    summaries = {
        name: report(labels[subset], probabilities[subset], cutoff, args.bootstrap, args.seed)
        for name in sorted(set(cohorts[labeled]))
        if (subset := labeled & (cohorts == name)).any()
    }
    results = {'mode': model.mode, 'threshold': cutoff, 'n_unlabeled': int((~labeled).sum()),
               'cohorts': summaries,
               'overall': report(labels[labeled], probabilities[labeled], cutoff, args.bootstrap, args.seed)
               if labeled.any() else None}
    (args.output / 'metrics.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
    print(f'Saved predictions and metrics to {args.output}')


if __name__ == '__main__':
    main()
