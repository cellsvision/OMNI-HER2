import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .data import LABELS, VDataAugmenter
from .model import HER2CSRNet, load_weights
from .peaks import get_local_maxima


def offsets(length, size, stride):
    end = max(0, length - size)
    return [*range(0, end, stride), end]


@torch.inference_mode()
def predict(model, image, device, size, stride):
    width, height = image.size
    normalize = VDataAugmenter().weak_augment
    if max(width, height) <= size:
        tensor = normalize(image.resize((size, size), Image.Resampling.BILINEAR))
        return model(tensor[None].to(device))[0].cpu().numpy(), width / size, height / size

    image = np.asarray(image)
    scores = np.zeros((len(LABELS), height, width), dtype=np.float32)
    coverage = np.zeros((height, width), dtype=np.float32)
    y_grid, x_grid = np.ogrid[:size, :size]
    center = size // 2
    weights = np.clip(1 - np.hypot(y_grid - center, x_grid - center) / center, 1e-3, 1)
    weights = weights.astype(np.float32)
    for y in offsets(height, size, stride):
        for x in offsets(width, size, stride):
            tile = image[y:y + size, x:x + size]
            h, w = tile.shape[:2]
            padded = np.empty((size, size, 3), dtype=np.uint8)
            padded[:] = tile.mean(axis=(0, 1))
            padded[:h, :w] = tile
            tensor = normalize(padded)
            prediction = model(tensor[None].to(device))[0, :, :h, :w].cpu().numpy()
            scores[:, y:y + h, x:x + w] += prediction * weights[:h, :w]
            coverage[y:y + h, x:x + w] += weights[:h, :w]
    scores /= coverage
    return scores, 1, 1


def main():
    parser = argparse.ArgumentParser(description='Detect HER2 cell centers in an RGB image.')
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--img-size', type=int, default=1024)
    parser.add_argument('--stride', type=int)
    parser.add_argument('--threshold', type=float, default=0.3)
    args = parser.parse_args()
    stride = args.img_size // 2 if args.stride is None else args.stride
    if args.img_size < 16 or args.img_size % 16 or not 0 < stride <= args.img_size:
        parser.error('Image size must be a positive multiple of 16 and stride must be within the tile size')
    device = torch.device(args.device)
    model = HER2CSRNet(out_ch=len(LABELS))
    load_weights(model, args.checkpoint)
    model.to(device).eval()
    with Image.open(args.image) as image:
        scores, scale_x, scale_y = predict(model, image.convert('RGB'), device, args.img_size, stride)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('label', 'x', 'y', 'score'))
        for label, heatmap in zip(LABELS, scores):
            for y, x in get_local_maxima(torch.from_numpy(heatmap), args.threshold):
                writer.writerow((label, x * scale_x, y * scale_y, float(heatmap[y, x])))


if __name__ == '__main__':
    main()
