"""Select a DCE phase using acquisition time relative to injection."""

import csv
from collections import defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np


def time_seconds(value):
    value = str(value).replace(':', '')
    hours, minutes, seconds = int(value[:2]), int(value[2:4]), float(value[4:] or 0)
    if not 0 <= hours < 24 or not 0 <= minutes < 60 or not 0 <= seconds < 60:
        raise ValueError(f'Invalid acquisition time {value!r}')
    return hours * 3600 + minutes * 60 + seconds


def select_phase(phases, target=90.0):
    phases = [(delay, item) for delay, item in phases if np.isfinite(delay) and delay >= 0]
    if not phases:
        raise ValueError('No post-injection DCE phase with known timing')
    return min(phases, key=lambda phase: (abs(phase[0] - target), phase[0]))


def nifti_phase(manifest, target):
    manifest = Path(manifest).resolve()
    with manifest.open(newline='', encoding='utf-8-sig') as stream:
        phases = [(float(row['seconds_after_injection']),
                   (manifest.parent / row['path'], row.get('frame', '').strip()))
                  for row in csv.DictReader(stream)]
    delay, (path, frame) = select_phase(phases, target)
    image = nib.load(path)
    if frame:
        index = int(frame)
        if len(image.shape) != 4 or not 0 <= index < image.shape[3]:
            raise ValueError(f'Invalid 4D frame index {index} for {path}')
        image = nib.Nifti1Image(np.asarray(image.dataobj[..., index], dtype=np.float32), image.affine)
    return image, delay


def dicom_volume(items):
    from pydicom import dcmread

    ori = np.asarray(items[0][1].ImageOrientationPatient, dtype=float).reshape(2, 3)
    normal = np.cross(*ori)
    for _, header in items:
        if (not np.allclose(header.ImageOrientationPatient, ori.ravel(), atol=1e-4)
                or not np.allclose(header.PixelSpacing, items[0][1].PixelSpacing, atol=1e-4)):
            raise ValueError('Inconsistent DICOM orientation or in-plane spacing')
    items = sorted(items, key=lambda item: np.asarray(item[1].ImagePositionPatient, float) @ normal)
    origin = np.asarray(items[0][1].ImagePositionPatient, float)
    locations = np.array([item[1].ImagePositionPatient for item in items], dtype=float)
    if len(items) < 2:
        raise ValueError('A phase must contain a 3D stack of single-frame DICOM slices')
    step = (locations[-1] - origin) / (len(items) - 1)
    if (step @ normal < 1e-4
            or not np.allclose(locations, origin + np.arange(len(items))[:, None] * step, atol=0.2)):
        raise ValueError('DICOM slice geometry is incomplete or irregular')
    rows, cols = map(float, items[0][1].PixelSpacing)
    slices = []
    for path, _ in items:
        ds = dcmread(path)
        pixels = ds.pixel_array.astype(np.float32)
        slices.append((pixels * float(ds.get('RescaleSlope', 1)) + float(ds.get('RescaleIntercept', 0))).T)
    affine = np.eye(4)
    affine[:3, :3] = np.column_stack((ori[0] * cols, ori[1] * rows, step))
    affine[:3, 3] = origin
    return nib.Nifti1Image(np.stack(slices, axis=-1), np.diag([-1, -1, 1, 1]) @ affine)


def dicom_phase(directory, target, injection_time=None):
    from pydicom import dcmread
    from pydicom.errors import InvalidDicomError

    volumes = defaultdict(list)
    starts = set()
    for path in sorted(Path(directory).rglob('*')):
        if not path.is_file():
            continue
        try:
            ds = dcmread(path, stop_before_pixels=True)
        except InvalidDicomError:
            continue
        if ds.get('Modality') != 'MR' or not ds.get('ImagePositionPatient'):
            continue
        key = (str(ds.SeriesInstanceUID),
               str(ds.get('TemporalPositionIdentifier', ds.get('AcquisitionNumber', ''))))
        volumes[key].append((path, ds))
        if ds.get('ContrastBolusStartTime'):
            starts.add(time_seconds(ds.ContrastBolusStartTime))

    if injection_time is None:
        if len(starts) != 1:
            raise ValueError('Supply --injection-time or a phase manifest when bolus timing is unavailable or inconsistent')
        start = starts.pop()
    else:
        start = time_seconds(injection_time)

    phases = []
    for items in volumes.values():
        times = []
        for _, ds in items:
            time = ds.get('AcquisitionTime')
            if time:
                # Unwrap times across midnight relative to injection.
                times.append((time_seconds(time) - start + 43200) % 86400 - 43200)
        positions = {tuple(float(x) for x in ds.ImagePositionPatient) for _, ds in items}
        if len(times) == len(items) and len(positions) == len(items) and len(items) > 1:
            phases.append((float(min(times)), items))
    delay, items = select_phase(phases, target)
    return dicom_volume(items), delay
