"""Shared, model-independent helpers of the system adapters.

Nothing here imports torch or upstream code at module import time: clean source checkouts at locked revisions,
local-only loading, strict checkpoints, native-resolution RGB only, explicit pixel mappings.
"""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import os
import sys

import numpy as np
from PIL import Image

from .base import file_sha256, verify_source, tensor_arrays  # noqa: F401  (re-exported)

def activate_source(root, lock, name):
    """Verify the clean locked checkout, expose it on sys.path, forbid hub access."""
    root = Path(root).resolve()
    entry = lock['models'][name]
    path = verify_source(root, entry['source_dir'], entry['source_revision'])
    package_root = str((path/entry.get('source_package_root', '.')).resolve())
    if package_root not in sys.path:
        sys.path.insert(0, package_root)
    os.environ['HF_HOME'] = str(root/'.cache/huggingface')
    os.environ['TORCH_HOME'] = str(root/'.cache/torch')
    os.environ['HF_HUB_OFFLINE'] = '1'
    activate_extra_site(root, entry)
    return Path(package_root)


def activate_extra_site(root, entry):
    """Expose a model-specific --no-deps package directory, never the shared venv.

    Each locked package must be installed there at exactly the locked version.
    """
    if 'extra_site_dir' not in entry:
        return None
    site = (Path(root)/entry['extra_site_dir']).resolve()
    for package, spec in entry['extra_packages'].items():
        metadata = site/f'{package}-{spec["version"]}.dist-info'/'METADATA'
        if not metadata.exists() or f'Version: {spec["version"]}' not in metadata.read_text():
            raise ValueError(f'{package}=={spec["version"]} is not installed in {site}')
        installed = sorted(p.name for p in site.glob(f'{package}-*.dist-info'))
        if installed != [f'{package}-{spec["version"]}.dist-info']:
            raise ValueError(f'Unexpected {package} installations in {site}: {installed}')
        loaded = sys.modules.get(package)
        if loaded is not None and not Path(loaded.__file__).resolve().is_relative_to(site):
            raise ValueError(f'{package} already imported from outside {site}')
    if str(site) not in sys.path:
        sys.path.insert(0, str(site))
    return site


def require_module_from(module, package_root):
    """Reject an upstream module imported from anywhere but the locked checkout."""
    location = Path(module.__file__).resolve()
    if not location.is_relative_to(Path(package_root).resolve()):
        raise ValueError(f'{module.__name__} was imported from {location}, not the locked source')


@contextmanager
def no_hub_downloads():
    """Make any Hugging Face Hub or Torch Hub download attempt fail loudly."""
    from unittest.mock import patch
    import torch
    import huggingface_hub

    def refuse(*args, **kwargs):
        raise RuntimeError('Network/hub access is forbidden during locked model loading')
    with patch.object(huggingface_hub, 'hf_hub_download', refuse), \
            patch.object(huggingface_hub, 'snapshot_download', refuse), \
            patch.object(torch.hub, 'load', refuse), \
            patch.object(torch.hub, 'load_state_dict_from_url', refuse):
        yield


def verify_checkpoint(root, lock, name, expected_config=None):
    """Length and SHA-256 of weights and config.json must match the lock."""
    entry = lock['models'][name]
    directory = Path(root)/entry['checkpoint_dir']
    weights = directory/entry['weights_file']
    if weights.stat().st_size != entry['weights_size_bytes'] or file_sha256(weights) != entry['weights_sha256']:
        raise ValueError('Checkpoint hash/length does not match the lock')
    if file_sha256(directory/'config.json') != entry['config_sha256']:
        raise ValueError('Checkpoint configuration does not match the lock')
    config = json.loads((directory/'config.json').read_text())
    if expected_config is not None and config != expected_config:
        raise ValueError(f'Unexpected checkpoint configuration: {config}')
    return directory, config


def strict_load_safetensors(model, filename):
    """Strict, shared-storage-aware load; rejects missing or unexpected tensors."""
    from safetensors.torch import load_model
    missing, unexpected = load_model(model, str(filename), strict=True, device='cpu')
    if missing or unexpected:  # load_model(strict=True) already raises; keep the guard explicit.
        raise RuntimeError(f'Checkpoint mismatch: missing={missing}, unexpected={unexpected}')
    return model


def read_native_rgb(sequence, resolution):
    """Load RGB as uint8 arrays; only native square images with plain EXIF orientation.

    RGBA is accepted only when alpha is 255 everywhere: dropping it is then lossless and gives the pixels the other
    adapters get from convert('RGB'). Any real transparency is rejected.
    """
    originals = []
    for path in sequence.paths:
        with Image.open(path) as image:
            if image.getexif().get(274, 1) != 1:
                raise ValueError('EXIF orientation needs a separately validated coordinate mapping')
            if image.mode == 'RGBA':
                if np.asarray(image.getchannel('A')).min() != 255:
                    raise ValueError('RGBA with transparent pixels; alpha handling is not supported')
            elif image.mode not in {'RGB', 'L', 'P'}:
                raise ValueError(f'Unsupported image mode {image.mode}; alpha handling is not supported')
            rgb = np.array(image.convert('RGB'))
        if rgb.shape != (resolution, resolution, 3):
            raise ValueError('Adapters accept only native-resolution square RGB images')
        originals.append(rgb)
    return originals


def view_hashes(array):
    return [hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest() for a in array]


def check_precision(device, precision):
    import torch
    if precision not in {'fp32', 'bf16'} or (precision == 'bf16' and device.type != 'cuda'):
        raise ValueError('Use fp32 on CPU; bf16 is supported only on a compatible GPU')
    if precision == 'bf16' and not torch.cuda.is_bf16_supported():
        raise ValueError('Requested bf16 is not supported; no silent precision fallback')
    # Experiment policy, applied immediately before inference.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def half_pixel_resize_matrix(input_wh, output_wh):
    """Model-pixel <- input-pixel map of a PIL-style resize with pixel centers at integers.

    u_model = s*(u_input + 0.5) - 0.5 with s = output/input per axis, i.e. the
    usual half-pixel convention. Valid for PIL resampling filters (centers
    aligned), not for align_corners=True samplers.
    """
    (wi, hi), (wo, ho) = input_wh, output_wh
    sx, sy = wo/wi, ho/hi
    return np.array([[sx, 0., (sx-1)/2], [0., sy, (sy-1)/2], [0., 0., 1.]])


def resample_to_input_grid(field, model_from_input, input_hw):
    """Bilinearly sample a model-resolution field (h, w, C) at every input pixel center.

    Input pixel (x, y) maps to model coordinates A @ (x, y, 1). Coordinates
    falling outside [0, w-1] x [0, h-1] (at most half a model pixel at the
    border) are clamped, i.e. edge values are replicated. Non-finite support
    propagates as NaN; nothing is filled.
    """
    field = np.asarray(field, dtype=np.float64)
    A = np.asarray(model_from_input, dtype=np.float64)
    if field.ndim != 3 or A.shape != (3, 3) or not np.allclose(A[[0, 1, 2], [1, 0, 0]], 0) \
            or not np.allclose(A[2], [0, 0, 1]):
        raise ValueError('Expected an (h, w, C) field and an axis-aligned affine pixel map')
    h, w = field.shape[:2]
    H, W = input_hw

    def axis(n_in, scale, offset, n_model):
        coordinate = np.clip(scale*np.arange(n_in) + offset, 0, n_model-1)
        lower = np.floor(coordinate).astype(int)
        upper = np.minimum(lower+1, n_model-1)
        return lower, upper, coordinate-lower
    x0, x1, wx = axis(W, A[0, 0], A[0, 2], w)
    y0, y1, wy = axis(H, A[1, 1], A[1, 2], h)
    top = field[y0][:, x0]*(1-wx)[None, :, None] + field[y0][:, x1]*wx[None, :, None]
    bottom = field[y1][:, x0]*(1-wx)[None, :, None] + field[y1][:, x1]*wx[None, :, None]
    return top*(1-wy)[:, None, None] + bottom*wy[:, None, None]


def fit_pinhole(points):
    """Least-squares pinhole K for a camera-frame point map at integer pixel centers.

    u = fx*X/Z + cx and v = fy*Y/Z + cy are fitted independently over finite
    points with Z > 0. Returns K and the RMS reprojection residual in pixels,
    which measures how far the native field is from one global pinhole.
    """
    points = np.asarray(points, dtype=np.float64)
    h, w = points.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    valid = np.isfinite(points).all(-1) & (points[..., 2] > 0)
    if valid.sum() < 16:
        raise ValueError('Too few valid points to fit intrinsics')
    X = points[..., 0][valid]/points[..., 2][valid]
    Y = points[..., 1][valid]/points[..., 2][valid]
    (fx, cx), *_ = np.linalg.lstsq(np.column_stack([X, np.ones_like(X)]), xx[valid], rcond=None)
    (fy, cy), *_ = np.linalg.lstsq(np.column_stack([Y, np.ones_like(Y)]), yy[valid], rcond=None)
    residual = np.sqrt(np.mean((fx*X+cx-xx[valid])**2 + (fy*Y+cy-yy[valid])**2))
    return np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]]), float(residual)


def unproject_camera_z(depth, K):
    """Integer-pixel-center camera-z unprojection, retaining invalid depth as NaN."""
    from .base import unproject
    depth = np.asarray(depth)
    yy, xx = np.mgrid[:depth.shape[0], :depth.shape[1]]
    pixels = np.column_stack([xx.ravel(), yy.ravel()])
    flat = depth.ravel()
    valid = np.isfinite(flat) & (flat > 0)
    cloud = np.full((len(flat), 3), np.nan)
    cloud[valid] = unproject(pixels[valid], flat[valid], K, convention='camera_z')
    return cloud.reshape(*depth.shape, 3)


def homogeneous(poses):
    poses = np.asarray(poses)
    if poses.shape[-2:] == (4, 4):
        return poses
    if poses.shape[-2:] != (3, 4):
        raise ValueError('Expected 3x4 or 4x4 poses')
    bottom = np.zeros((*poses.shape[:-2], 1, 4), dtype=poses.dtype)
    bottom[..., 0, 3] = 1
    return np.concatenate([poses, bottom], axis=-2)
