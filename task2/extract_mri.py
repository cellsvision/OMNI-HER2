import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy import ndimage as ndi

from .dce import dicom_phase, nifti_phase
from .model import MRI_DIM
from .roi import bbox, native_to_ras, propose
from .triad import load_encoder, pool_features


ROI_CONFIG = {
    'posterior_margin_mm': 15., 'si_margin_mm': 15., 'skin_margin_mm': 3.,
    'min_protrusion_mm': 6., 'body_threshold_fraction': .05, 'contour_close_mm': 3.,
    'z_smooth_mm': 4.,
}


def prepare(image, mask_image=None, spacing=(2., 2., 2.), max_shape=(128, 192, 192)):
    original = image.get_fdata(dtype=np.float32)
    if original.ndim != 3 or not np.isfinite(original).all():
        raise ValueError('Expected a finite 3D DCE phase')
    ras, ras_spacing, forward, inverse = native_to_ras(image, original)
    if mask_image is not None:
        if mask_image.shape != original.shape or not np.allclose(mask_image.affine, image.affine, atol=1e-4):
            raise ValueError('Breast mask and DCE phase must share a native grid')
        mask_pixels = mask_image.get_fdata(dtype=np.float32)
        if not np.isfinite(mask_pixels).all():
            raise ValueError('Non-finite breast mask')
        mask = nib.orientations.apply_orientation(mask_pixels > 0, forward)
    else:
        mask = propose(ras, ras_spacing, ROI_CONFIG)
    box = bbox(mask)
    bounds = tuple(slice(start, stop) for start, stop in box)
    crop = ras[bounds]
    weights = mask[bounds]
    nonzero = weights & (crop != 0)
    if not nonzero.any():
        raise ValueError('Breast ROI contains no MRI signal')
    values = crop[nonzero]
    low, high = np.percentile(values, [1, 99])
    clipped = np.clip(values, low, high)
    normalized = np.zeros_like(crop)
    normalized[nonzero] = (clipped - clipped.mean()) / max(float(clipped.std()), 1e-8)
    tensor = normalized.transpose(2, 0, 1)
    weight = weights.astype(np.float32).transpose(2, 0, 1)
    shape = np.asarray(tensor.shape)
    nominal = np.maximum(2, np.rint(shape * ras_spacing[[2, 0, 1]] / np.asarray(spacing)))
    limit = np.asarray(max_shape)
    scale = max(1., float((nominal / limit).max()))
    target = np.maximum(2, np.minimum(limit, np.rint(nominal / scale))).astype(int)
    if tuple(target) != tensor.shape:
        tensor = ndi.zoom(tensor, target / shape, order=1, mode='nearest')
        weight = ndi.zoom(weight, target / shape, order=1, mode='nearest')
    if not (weight > 0).any():
        raise ValueError('Breast ROI disappeared after resampling')
    padded = ((target + 31) // 32) * 32
    if np.prod(padded // 32) == 1:
        padded[int(np.argmax(target))] += 32
    pad = [(0, int(end - size)) for size, end in zip(target, padded)]
    geometry = {
        'roi_bbox': box, 'ras_shape': list(ras.shape), 'native_shape': list(original.shape),
        'crop_dhw': shape.tolist(), 'resampled_dhw': target.tolist(),
        'ras_to_native': inverse.tolist(), 'affine': image.affine.tolist(),
    }
    return (torch.from_numpy(np.pad(tensor, pad))[None, None],
            torch.from_numpy(np.pad(weight, pad))[None, None], geometry)


def restore_native(volume, geometry, order=1):
    crop = volume[tuple(slice(0, n) for n in geometry['resampled_dhw'])]
    target = np.array(geometry['crop_dhw'])
    if crop.shape != tuple(target):
        crop = ndi.zoom(crop, target / np.array(crop.shape), order=order, mode='nearest')
    ras = np.zeros(geometry['ras_shape'], np.float32)
    bounds = tuple(slice(start, stop) for start, stop in geometry['roi_bbox'])
    ras[bounds] = crop.transpose(1, 2, 0)
    return nib.orientations.apply_orientation(ras, np.asarray(geometry['ras_to_native']))


@torch.inference_mode()
def encode(encoder, image, mask, device):
    vector = pool_features(encoder(image.to(device)), mask.to(device))[0].cpu().numpy()
    if vector.shape != (MRI_DIM,) or not np.isfinite(vector).all():
        raise ValueError('Expected a finite 1120-dimensional Triad vector')
    return vector


def main():
    parser = argparse.ArgumentParser(description='Select a DCE phase and extract ROI-weighted Triad features.')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--phase-manifest', type=Path)
    source.add_argument('--dicom-dir', type=Path)
    source.add_argument('--phase-image', type=Path, help='An already selected 3D NIfTI phase')
    parser.add_argument('--injection-time', help='DICOM scanner local time as HHMMSS[.ffffff]')
    parser.add_argument('--target-seconds', type=float, default=90.)
    parser.add_argument('--mask', type=Path, help='Optional breast mask in the selected phase native grid')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cam-input', type=Path, help='Optional preprocessed image, weights and geometry for Grad-CAM')
    parser.add_argument('--spacing', type=float, nargs=3, default=(2., 2., 2.))
    parser.add_argument('--max-shape', type=int, nargs=3, default=(128, 192, 192))
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if (not np.isfinite(args.target_seconds) or args.target_seconds < 0
            or any(not np.isfinite(v) or v <= 0 for v in args.spacing)
            or any(v < 64 or v % 32 for v in args.max_shape)):
        parser.error('Invalid target time, spacing, or maximum shape')
    if args.phase_manifest:
        image, delay = nifti_phase(args.phase_manifest, args.target_seconds)
    elif args.dicom_dir:
        image, delay = dicom_phase(args.dicom_dir, args.target_seconds, args.injection_time)
    else:
        image, delay = nib.load(args.phase_image), None
    mask = nib.load(args.mask) if args.mask else None
    tensor, weight, geometry = prepare(image, mask, args.spacing, args.max_shape)
    geometry['seconds_after_injection'] = delay
    encoder = load_encoder(args.checkpoint, args.device)
    vector = encode(encoder, tensor, weight, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('wb') as stream:
        np.savez_compressed(stream, feature=vector, geometry=json.dumps(geometry))
    if args.cam_input:
        args.cam_input.parent.mkdir(parents=True, exist_ok=True)
        with args.cam_input.open('wb') as stream:
            np.savez_compressed(stream, image=tensor.numpy(), roi=weight.numpy(),
                                feature=vector, geometry=json.dumps(geometry))
    print(f'Saved {args.output}')


if __name__ == '__main__':
    main()
