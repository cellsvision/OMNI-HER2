import argparse
import csv
import json
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
import torch
from PIL import Image
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.morphology import convex_hull_image
from torch.nn import functional as F

from .data import load_ihc
from .evaluate import add_checkpoint_args, model_for_args
from .extract_mri import restore_native
from .triad import load_encoder, pool_features


def volume_cam(activation, gradient):
    """Compute a channel-weighted 3D CAM from B,C,D,H,W tensors."""
    weights = gradient.mean(dim=(2, 3, 4), keepdim=True)
    return torch.relu((weights * activation).sum(dim=1, keepdim=True))


def align_triad_cam(cam, shape, stage):
    """Interpolate on the Triad sampling lattice and extend the final centers to the grid edge."""
    jump = 2 ** (stage - 1)
    if tuple(cam.shape[2:]) != tuple((size + jump - 1) // jump for size in shape):
        raise ValueError('Unexpected Triad stage sampling grid')
    extent = tuple((n - 1) * jump + 1 for n in cam.shape[2:])
    aligned = F.interpolate(cam, size=extent, mode='trilinear', align_corners=True)
    padding = [v for size, stop in zip(reversed(shape), reversed(extent)) for v in (0, size - stop)]
    return F.pad(aligned, padding, mode='replicate')


def normalize(values):
    values = np.asarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError('A Grad-CAM map contains non-finite values')
    maximum = float(values.max())
    return values / maximum if maximum > 0 else np.zeros_like(values)


def compute_maps(model, encoder, ihc, image, roi, stats, stages, target, cutoff, cached):
    ihc = ihc.detach()
    image = image.detach().requires_grad_(True)
    all_stages = encoder(image)
    feature = pool_features(all_stages, roi)
    cached = torch.as_tensor(cached, device=feature.device, dtype=feature.dtype)[None, :]
    if feature.shape != cached.shape or not torch.allclose(feature.detach(), cached, atol=1e-4, rtol=1e-3):
        raise ValueError('MRI feature mismatch between the Triad checkpoint and extraction input')
    mean, std = (torch.as_tensor(x, device=feature.device, dtype=feature.dtype) for x in stats)
    mask = torch.ones(ihc.shape[:2], device=ihc.device, dtype=torch.bool)
    logits, attention = model(ihc, mask, (feature - mean) / std, return_attention=True)
    logit = logits[0]
    probability = float(logit.detach().sigmoid())
    positive = probability >= cutoff if target == 'predicted' else target == 'positive'
    selected = [all_stages[stage - 1] for stage in stages]
    grad_mri = torch.autograd.grad(logit if positive else -logit, selected)
    ihc_attention = attention[0].detach().cpu().numpy()
    mri_cams = {}
    for stage, activation, gradient in zip(stages, selected, grad_mri):
        cam = volume_cam(activation, gradient).detach()
        cam = align_triad_cam(cam, image.shape[2:], stage)
        mri_cams[stage] = (cam * (roi > 0))[0, 0].cpu().numpy()
    return ihc_attention, mri_cams, probability, 'positive' if positive else 'negative'


def attention_tissue_mask(rgb, coverage):
    """Estimate display foreground within the sampled patch coverage."""
    rgb = rgb.astype(np.float32) / 255.0
    brightest = rgb.max(axis=-1)
    chroma = brightest - rgb.min(axis=-1)
    saturation = np.divide(chroma, brightest, out=np.zeros_like(chroma), where=brightest > 1e-6)
    white_distance = np.sqrt(np.mean((1.0 - rgb) ** 2, axis=-1))
    score = np.maximum(saturation, white_distance)
    valid = coverage & ((brightest > 0.06) | (chroma > 0.03))
    covered = score[valid]
    threshold = threshold_otsu(covered) if covered.size and np.ptp(covered) >= 1e-6 else 0.015
    tissue = valid & (score > np.clip(threshold, 0.015, 0.10))
    tissue = ndi.binary_closing(ndi.binary_opening(tissue)) & coverage
    tissue = ndi.binary_fill_holes(tissue) & coverage
    labels, _ = ndi.label(tissue)
    for label, bounds in enumerate(ndi.find_objects(labels), start=1):
        component = labels[bounds] == label
        if component.sum() >= 50:
            tissue[bounds] |= convex_hull_image(component)
    return tissue & coverage


def attention_heatmap(base, positions, weights, slide_size):
    """Render the MIL weights in thumbnail coordinates using mask-aware smoothing."""
    height, width = base.shape[:2]
    scale = np.asarray((width, height)) / slide_size
    canvas = np.zeros((height, width), np.float32)
    coverage = np.zeros_like(canvas, dtype=bool)
    for box, weight in zip(positions, weights):
        x1, y1 = np.maximum(0, np.floor(box[:2] * scale)).astype(int)
        x2, y2 = np.minimum((width, height), np.ceil(box[2:] * scale)).astype(int)
        if x2 <= x1 or y2 <= y1:
            continue
        region = canvas[y1:y2, x1:x2]
        np.maximum(region, weight, out=region)
        coverage[y1:y2, x1:x2] = True
    tissue = attention_tissue_mask(base, coverage)
    sigma = 16 * max(height, width) / 2000.0
    numerator = ndi.gaussian_filter(canvas * tissue, sigma)
    denominator = ndi.gaussian_filter(tissue.astype(np.float32), sigma)
    heatmap = np.divide(numerator, denominator, out=np.zeros_like(canvas),
                        where=tissue & (denominator > 1e-6))
    return normalize(heatmap)


def pathology_visualization(slide_path, positions, weights, output, max_size):
    import openslide

    with openslide.OpenSlide(str(slide_path)) as slide:
        base = np.asarray(slide.get_thumbnail((max_size, max_size)).convert('RGB'))
        heat = attention_heatmap(base, positions, weights, np.asarray(slide.dimensions))
    grayscale = (heat * 255).astype(np.uint8)
    color = cv2.applyColorMap(grayscale, cv2.COLORMAP_JET)[:, :, ::-1]
    strength = np.clip((heat - 0.08) / (1.0 - 0.08), 0.0, 1.0)
    alpha = (0.85 * strength ** 1.5)[..., None]
    Image.fromarray(((1 - alpha) * base + alpha * color).astype(np.uint8)).save(output / 'ihc_overlay.png')
    Image.fromarray(grayscale).save(output / 'ihc_heatmap.png')


def mri_visualization(path, background, heatmap, mask, affine):
    def canonical(values):
        return np.asarray(nib.as_closest_canonical(nib.Nifti1Image(values, affine)).dataobj)

    background = canonical(background)
    heatmap = canonical(heatmap)
    mask = canonical(mask.astype(np.uint8)).astype(bool)
    foreground = background[mask]
    if foreground.size:
        low, high = np.percentile(foreground, [1, 99])
        background = np.clip((background - low) / max(float(high - low), 1e-8), 0, 1)
    slices = np.flatnonzero(mask.any(axis=(0, 1)))
    if not len(slices):
        raise ValueError('No breast ROI slices to display')
    selection = slices[np.linspace(0, len(slices) - 1, min(len(slices), 8), dtype=int)]
    sheet = Image.new('RGB', (256 * min(len(selection), 4), 256 * ((len(selection) + 3) // 4)))
    for index, z in enumerate(selection):
        gray = (background[:, :, z].T[::-1] * 255).astype(np.uint8)
        heat = heatmap[:, :, z].T[::-1]
        gray = cv2.resize(gray, (256, 256))
        heat = cv2.resize(heat, (256, 256))
        color = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
        alpha = 0.55 * heat[..., None]
        overlay = ((1 - alpha) * gray[..., None] + alpha * color).astype(np.uint8)
        sheet.paste(Image.fromarray(overlay), ((index % 4) * 256, (index // 4) * 256))
    sheet.save(path)


def main():
    parser = argparse.ArgumentParser(description='Export IHC MIL attention and MRI Grad-CAM for a fusion prediction.')
    add_checkpoint_args(parser)
    parser.add_argument('--ihc-features', type=Path, required=True)
    parser.add_argument('--slide', type=Path, required=True)
    parser.add_argument('--control-boxes', type=Path)
    parser.add_argument('--mri-input', type=Path, required=True, help='NPZ from extract_mri --cam-input')
    parser.add_argument('--triad-checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stages', type=int, choices=range(1, 7), nargs='+', default=[1, 2, 3])
    parser.add_argument('--target', choices=('positive', 'negative', 'predicted'), default='positive',
                        help='Target class for MRI Grad-CAM')
    parser.add_argument('--thumbnail-size', type=int, default=2048)
    args = parser.parse_args()
    if args.thumbnail_size < 1:
        parser.error('Thumbnail size must be positive')
    model, stats, cutoff, cap = model_for_args(args)
    if model.mode != 'fusion':
        parser.error('This visualization requires a fusion checkpoint')
    model.requires_grad_(False)
    values, positions = load_ihc(args.ihc_features, args.control_boxes, cap)
    ihc = torch.from_numpy(values)[None].to(args.device)
    with np.load(args.mri_input, allow_pickle=False) as data:
        image = torch.from_numpy(data['image']).to(args.device)
        roi = torch.from_numpy(data['roi']).to(args.device)
        cached = data['feature']
        geometry = json.loads(data['geometry'].item())
    encoder = load_encoder(args.triad_checkpoint, args.device)
    attention, maps, probability, target = compute_maps(
        model, encoder, ihc, image, roi, stats, list(dict.fromkeys(args.stages)), args.target, cutoff, cached,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'ihc_patches.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('x1', 'y1', 'x2', 'y2', 'attention_weight'))
        writer.writerows((*box, float(weight)) for box, weight in zip(positions, attention))
    pathology_visualization(args.slide, positions, attention, args.output, args.thumbnail_size)
    affine = np.asarray(geometry['affine'])
    native_roi = restore_native((roi[0, 0].cpu().numpy() > 0).astype(np.float32), geometry, order=0) > 0
    background = restore_native(image[0, 0].cpu().numpy(), geometry) * native_roi
    for stage, cam in maps.items():
        values = normalize(restore_native(cam, geometry) * native_roi)
        nib.save(nib.Nifti1Image(values, affine), args.output / f'mri_stage{stage}_gradcam.nii.gz')
        mri_visualization(args.output / f'mri_stage{stage}_overlay.png', background, values, native_roi, affine)
    (args.output / 'prediction.json').write_text(
        json.dumps({'fish_positive_probability': probability, 'threshold': cutoff,
                    'ihc_method': 'mil_attention', 'target': target, 'mri_stages': list(maps)}, indent=2) + '\n'
    )


if __name__ == '__main__':
    main()
