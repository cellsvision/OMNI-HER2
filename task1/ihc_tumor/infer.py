import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from .config import DEFAULT_CONFIG, read_config
from .data import normalize
from .model import build_model, load_weights


def offsets(length, size, stride):
    end = max(0, length - size)
    return [*range(0, end, stride), end]


@torch.inference_mode()
def predict(model, image, size, overlap, classes, align_corners, device):
    height, width = image.shape[:2]
    tile_w, tile_h = size
    logits = np.zeros((classes, height, width), dtype=np.float32)
    for y in offsets(height, tile_h, tile_h - overlap):
        for x in offsets(width, tile_w, tile_w - overlap):
            tile = image[y:y + tile_h, x:x + tile_w]
            h, w = tile.shape[:2]
            padded = cv2.copyMakeBorder(tile, 0, tile_h - h, 0, tile_w - w, cv2.BORDER_REPLICATE)
            tensor = torch.from_numpy(normalize(padded)[None]).to(device)
            prediction = F.interpolate(model(tensor), size=(tile_h, tile_w), mode='bilinear',
                                       align_corners=align_corners)
            logits[:, y:y + h, x:x + w] += prediction[0, :, :h, :w].cpu().numpy()
    # Averaging across overlapping tiles uses the same divisor for every class.
    return logits.argmax(axis=0).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description='Segment background, invasive and in situ regions.')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='Output class-ID PNG')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--tile-size', type=int, help='Square inference tile size in pixels')
    parser.add_argument('--overlap', type=int, help='Tile overlap in pixels. Defaults to one quarter of the tile.')
    parser.add_argument('--source-mpp', type=float)
    parser.add_argument('--target-mpp', type=float, default=0.25)
    args = parser.parse_args()

    cfg = read_config(args.config)
    size = cfg.TEST.IMAGE_SIZE if args.tile_size is None else (args.tile_size, args.tile_size)
    overlap = min(size) // 4 if args.overlap is None else args.overlap
    if min(size) < 32 or any(value % 8 for value in size) or not 0 <= overlap < min(size):
        parser.error('Tile dimensions must be multiples of 8 and at least 32, with overlap smaller than the tile')
    if args.source_mpp is not None and min(args.source_mpp, args.target_mpp) <= 0:
        parser.error('Microns per pixel must be positive')
    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Could not read {args.image}')
    h, w = image.shape[:2]
    if args.source_mpp is not None and args.source_mpp != args.target_mpp:
        scale = args.source_mpp / args.target_mpp
        image = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))))

    device = torch.device(args.device)
    model = build_model(cfg.DATASET.NUM_CLASSES, augment=False)
    load_weights(model, args.checkpoint)
    model.to(device).eval()
    mask = predict(model, image, size, overlap, cfg.DATASET.NUM_CLASSES, cfg.MODEL.ALIGN_CORNERS, device)
    if mask.shape != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask).save(args.output, format='PNG')


if __name__ == '__main__':
    main()
