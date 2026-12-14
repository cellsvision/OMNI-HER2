"""Breast ROI proposals from geometric landmarks.

In canonical RAS, increasing Y is anterior. Bilateral anterior protrusion
relative to the midline skin contour helps estimate the posterior ROI boundary.
"""
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi


def largest_component(mask):
    labels, n = ndi.label(mask)
    if not n:
        return np.zeros_like(mask, dtype=bool)
    count = np.bincount(labels.ravel())
    count[0] = 0
    return labels == count.argmax()


def native_to_ras(image, original):
    if not np.isfinite(image.affine).all() or abs(np.linalg.det(image.affine[:3, :3])) < 1e-10:
        raise ValueError('Invalid/singular NIfTI spatial affine')
    start = nib.orientations.io_orientation(image.affine)
    ras = nib.orientations.axcodes2ornt(('R','A','S'))
    forward = nib.orientations.ornt_transform(start, ras)
    inverse = nib.orientations.ornt_transform(ras, start)
    affine = image.affine @ nib.orientations.inv_ornt_aff(forward, original.shape)
    data = nib.orientations.apply_orientation(original, forward)
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    return np.ascontiguousarray(data), spacing, forward, inverse


def bbox(mask):
    indices = np.where(mask)
    if not len(indices[0]):
        raise ValueError('Empty ROI')
    return [[int(v.min()), int(v.max())+1] for v in indices]


def propose(data, spacing, config):
    """Estimate a bilateral breast mask from the anterior contour."""
    _, ny, nz = data.shape
    if min(data.shape) < 8:
        raise ValueError('Volume too small for anatomical ROI estimation')
    foreground = data[data > 0]
    if not foreground.size:
        raise ValueError('No positive MRI signal for anatomical contour estimation')
    threshold = max(float(np.percentile(foreground,99))*config['body_threshold_fraction'],
                    float(np.percentile(foreground,1)))
    sigma = np.array([1.,1.])/spacing[:2]
    close_iter = max(1, int(np.ceil(config['contour_close_mm']/float(min(spacing[:2])))))
    body = np.zeros(data.shape, bool)
    anterior = np.full(nz, np.nan)
    protrusion = np.full(nz, np.nan)
    for z in range(nz):
        mask = ndi.gaussian_filter(data[:,:,z], sigma) > threshold
        mask = ndi.binary_closing(mask, iterations=close_iter)
        mask = ndi.binary_fill_holes(largest_component(mask))
        body[:,:,z] = mask
        xs = np.flatnonzero(mask.any(axis=1))
        if len(xs) < 20:
            continue
        lo, hi = int(xs[0]), int(xs[-1])
        width = hi - lo
        mid = (lo + hi) / 2
        front = np.where(mask, np.arange(ny)[None,:], -1).max(axis=1)
        center = front[int(mid-.05*width):int(mid+.05*width)+1]
        left = front[int(lo+.08*width):int(mid-.1*width)]
        right = front[int(mid+.1*width):int(hi-.08*width)]
        if min(len(center), len(left), len(right)) < 2:
            continue
        central_front = float(np.median(center))
        lf, rf = float(np.percentile(left,90)), float(np.percentile(right,90))
        anterior[z] = central_front
        protrusion[z] = (min(lf, rf) - central_front) * spacing[1]
    valid = np.isfinite(anterior)
    if valid.sum() < 3:
        raise ValueError('Cannot identify a stable midline anterior contour')
    breast_slices = valid & (protrusion >= config['min_protrusion_mm'])
    labels, n = ndi.label(breast_slices)
    if not n:
        raise ValueError('Cannot identify bilateral breast protrusion')
    count = np.bincount(labels)
    count[0] = 0
    selected = np.flatnonzero(labels == count.argmax())
    if len(selected) >= 3:
        zpad = int(np.ceil(config['si_margin_mm'] / spacing[2]))
        z0 = max(0, int(selected[0]) - zpad)
        z1 = min(nz, int(selected[-1]) + 1 + zpad)
    else:
        # Keep all slices when there are too few landmarks to estimate axial extent.
        z0, z1 = 0, nz
    central = np.interp(np.arange(nz), np.flatnonzero(valid), anterior[valid])
    central = ndi.median_filter(central,size=5,mode='nearest')
    central = ndi.gaussian_filter1d(central,max(.5,config['z_smooth_mm']/spacing[2]),mode='nearest')
    cut = np.maximum(0, central-config['posterior_margin_mm']/spacing[1])
    # Expand the contour in physical units to avoid thresholding away skin or
    # weak peripheral tissue. The posterior boundary is defined separately.
    distance = ndi.distance_transform_edt(~body, sampling=spacing)
    tissue = body | (distance <= config['skin_margin_mm'])
    roi = tissue & (np.arange(ny)[None,:,None] >= cut[None,None,:])
    roi[:, :, :z0] = False
    roi[:, :, z1:] = False
    return roi

