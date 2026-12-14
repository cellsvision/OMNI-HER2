import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from .data import control_boxes, outside_controls
from .model import IHC_DIM


# Unit optical-density vectors for hematoxylin and DAB, in RGB order.
IHC_STAIN_VECTORS = np.array([[0.650, 0.704, 0.286], [0.268, 0.570, 0.776]],
                             dtype=np.float32)
IHC_STAIN_INVERSE = np.linalg.pinv(IHC_STAIN_VECTORS)


def tissue_mask(image):
    """Find hematoxylin- or DAB-stained tissue on the IHC thumbnail."""
    rgb = np.asarray(image.convert('RGB'), dtype=np.float32)
    optical_density = -np.log((rgb + 1.0) / 256.0)
    stain_density = np.maximum(optical_density @ IHC_STAIN_INVERSE, 0.0)
    fit = stain_density @ IHC_STAIN_VECTORS
    residual = np.linalg.norm(optical_density - fit, axis=-1)
    signal = np.linalg.norm(optical_density, axis=-1)
    chroma = np.ptp(optical_density, axis=-1)

    # Accept either stain and reject near-neutral pixels and poorly fitted colors.
    mask = ((stain_density.max(axis=-1) >= 0.07) & (chroma >= 0.025)
            & (residual <= 0.55 * signal))
    # Bridge small gaps between stained structures and remove isolated specks.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= 8
    keep[0] = False
    return keep[labels]


def slide_spacing(slide, override):
    import openslide

    if override is not None:
        return np.repeat(override, 2)
    try:
        spacing = np.array([float(slide.properties[key])
                            for key in (openslide.PROPERTY_NAME_MPP_X, openslide.PROPERTY_NAME_MPP_Y)])
        if not np.isfinite(spacing).all() or (spacing <= 0).any():
            raise ValueError
        return spacing
    except (KeyError, ValueError) as exc:
        raise ValueError('Slide has no usable MPP metadata. Supply --source-mpp.') from exc


def window_positions(shape, footprint, stride, mask, tissue_fraction):
    width, height = shape
    fw, fh = footprint
    scale = np.array([mask.shape[1] / width, mask.shape[0] / height])
    integral = cv2.integral(mask.astype(np.uint8), sdepth=cv2.CV_64F)
    for y in range(0, height, stride[1]):
        for x in range(0, width, stride[0]):
            x2, y2 = min(x + fw, width), min(y + fh, height)
            x0m, y0m = np.floor(np.array([x, y]) * scale).astype(int)
            x1m, y1m = np.ceil(np.array([x2, y2]) * scale).astype(int)
            count = integral[y1m, x1m] - integral[y0m, x1m] - integral[y1m, x0m] + integral[y0m, x0m]
            area = max(1, (x1m - x0m) * (y1m - y0m))
            if count > 0 and count / area * (x2 - x) * (y2 - y) / (fw * fh) >= tissue_fraction:
                yield x, y, x + fw, y + fh


def read_tile(slide, box, level):
    x, y, x2, y2 = box
    downsample = slide.level_downsamples[level]
    size = (max(1, round((x2 - x) / downsample)), max(1, round((y2 - y) / downsample)))
    rgba = slide.read_region((int(x), int(y)), level, size)
    rgb = Image.new('RGB', size, 'white')
    rgb.paste(rgba, mask=rgba.getchannel('A'))
    return rgb.resize((448, 448), Image.Resampling.BICUBIC)


@torch.inference_mode()
def extract(slide, model, transform, device, source_mpp=None, stride=448, tissue_fraction=0.2,
            batch_size=32, boxes=None, normalize=False):
    mpp = slide_spacing(slide, source_mpp)
    thumb = slide.get_thumbnail(tuple(np.maximum(1, np.rint(np.asarray(slide.dimensions) * mpp / 6)).astype(int)))
    mask = tissue_mask(thumb)
    footprint = tuple(np.maximum(1, np.rint(448 / mpp)).astype(int))
    step = tuple(np.maximum(1, np.rint(stride / mpp)).astype(int))
    positions = np.asarray(list(window_positions(slide.dimensions, footprint, step, mask, tissue_fraction)),
                           dtype=np.int64).reshape(-1, 4)
    if boxes is not None:
        positions = positions[outside_controls(positions, boxes)]
    if not len(positions):
        raise ValueError('No foreground patches satisfy the tissue and control-region criteria')
    level = slide.get_best_level_for_downsample(float(1 / max(mpp)))
    features = []
    for start in range(0, len(positions), batch_size):
        tiles = [transform(read_tile(slide, box, level)) for box in positions[start:start + batch_size]]
        values = model.encode_image(torch.stack(tiles).to(device), proj_contrast=True, normalize=normalize)
        if values.shape != (len(tiles), IHC_DIM) or not torch.isfinite(values).all():
            raise ValueError('Expected finite 512-dimensional CONCH features')
        features.append(values.float().cpu().numpy().astype(np.float16))
    return {'feature_list_pool': np.concatenate(features), 'positions': positions,
            'slide_dimensions': np.asarray(slide.dimensions), 'source_mpp': mpp,
            'patch_mpp': np.float32(1), 'patch_size': np.int32(448)}


def main():
    parser = argparse.ArgumentParser(description='Extract CONCH patch features from an IHC whole-slide image.')
    parser.add_argument('--slide', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--control-boxes', type=Path)
    parser.add_argument('--source-mpp', type=float)
    parser.add_argument('--stride', type=int, default=448)
    parser.add_argument('--tissue-fraction', type=float, default=0.2)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--normalize-embeddings', action='store_true')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if (not 1 <= args.stride <= 448 or not 0 < args.tissue_fraction <= 1 or args.batch_size < 1
            or (args.source_mpp is not None and not (np.isfinite(args.source_mpp) and args.source_mpp > 0))):
        parser.error('Invalid stride, tissue fraction, batch size, or MPP')
    import openslide
    from conch.open_clip_custom import create_model_from_pretrained

    model, transform = create_model_from_pretrained(
        'conch_ViT-B-16', checkpoint_path=str(args.checkpoint), device=args.device,
    )
    with openslide.OpenSlide(str(args.slide)) as slide:
        features = extract(slide, model.eval(), transform, args.device, args.source_mpp,
                           args.stride, args.tissue_fraction, args.batch_size,
                           control_boxes(args.control_boxes), args.normalize_embeddings)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('wb') as stream:
        np.savez_compressed(stream, **features)
    print(f'Saved {len(features["positions"])} patches to {args.output}')


if __name__ == '__main__':
    main()
