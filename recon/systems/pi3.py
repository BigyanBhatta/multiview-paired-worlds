"""RGB-only (track R) adapter for the original pi3 checkpoint (yyfz233/Pi3).

Source: yyfz/Pi3 at the locked revision, unmodified; class ``Pi3`` (not Pi3X).

pi3 is permutation-equivariant and reference-free: it has no reference view
and predicts camera-to-world poses in an arbitrary frame. The adapter keeps
the input order fixed (reference = input index 0, as for every other system)
and, as a documented post-hoc wrapper step, re-expresses all poses in input
view 0's camera frame: world_to_camera_i = inv(c2w_i) @ c2w_0. Camera-frame
geometry does not depend on that choice.

Preprocessing is the official ``load_images_as_tensor`` (PIXEL_LIMIT 255000,
sides multiples of 14, PIL Lanczos, values in [0, 1]; the network normalizes
internally). For 518-square inputs it resizes to 504 x 504, so this adapter
does NOT have an identity pixel map. Model pixel = A @ input pixel with the
half-pixel-center map u' = s(u + 0.5) - 0.5, s = 504/518.

Native outputs (copied before any adapter step): ``local_points`` in each
camera's OpenCV frame (z = exp(.) is camera-z depth by construction),
``points`` = c2w @ local_points, ``conf`` logits, ``camera_poses`` (c2w).
The canonical geometry resamples local points bilinearly from the 504 grid to
every 518 input pixel center with the same map (edge-clamped at the outer
half model pixel), so landmarks and masks in input pixels apply directly. K
is not predicted: a least-squares pinhole fit to the native local points is
reported (input-pixel frame).
"""
from pathlib import Path
import shutil
import tempfile

import numpy as np

from .support import (activate_source, check_precision, file_sha256, fit_pinhole,
                                 half_pixel_resize_matrix, no_hub_downloads, read_native_rgb,
                                 require_module_from, resample_to_input_grid, strict_load_safetensors,
                                 tensor_arrays, verify_checkpoint, view_hashes)

NAME = 'pi3'
EXPECTED_CONFIG = {'decoder_size': 'large', 'pos_type': 'rope100'}
PIXEL_LIMIT = 255000
PATCH = 14


def official_target_size(width, height, pixel_limit=PIXEL_LIMIT):
    """Independent re-implementation of load_images_as_tensor's size rule."""
    scale = (pixel_limit/(width*height))**0.5 if width*height > 0 else 1
    w_target, h_target = width*scale, height*scale
    k, m = round(w_target/PATCH), round(h_target/PATCH)
    while (k*PATCH)*(m*PATCH) > pixel_limit:
        if k/m > w_target/h_target:
            k -= 1
        else:
            m -= 1
    return max(1, k)*PATCH, max(1, m)*PATCH


def reference_resize(originals, size):
    """Independent PIL Lanczos resize + [0, 1] scaling for the bit-exact check."""
    from PIL import Image
    return np.stack([np.asarray(Image.fromarray(rgb).resize(size, Image.Resampling.LANCZOS), dtype=np.float32)/255
                     for rgb in originals]).transpose(0, 3, 1, 2)


def preprocess(root, lock, sequence):
    """Run the official loader on an ordered private copy of the sequence."""
    package_root = activate_source(root, lock, NAME)
    resolution = lock['resolution']
    originals = read_native_rgb(sequence, resolution)
    from pi3.utils import basic
    require_module_from(basic, package_root)
    # The official loader reads a directory in sorted filename order. Copies
    # named by input index preserve order and duplicates exactly.
    with tempfile.TemporaryDirectory(prefix='pi3-input-') as directory:
        for index, (path, expected) in enumerate(zip(sequence.paths, sequence.hashes)):
            copy = Path(directory)/f'{index:03d}{path.suffix.lower()}'
            shutil.copyfile(path, copy)
            if file_sha256(copy) != expected:
                raise ValueError('Copied RGB differs from the locked input')
        tensors = basic.load_images_as_tensor(directory, interval=1, PIXEL_LIMIT=PIXEL_LIMIT, verbose=False)
    out_w, out_h = official_target_size(resolution, resolution)
    if tuple(tensors.shape) != (len(sequence.paths), 3, out_h, out_w):
        raise ValueError('Unexpected processed image shape or dropped image')
    array = tensors.detach().cpu().numpy()
    max_error = float(np.abs(array-reference_resize(originals, (out_w, out_h))).max())
    if not np.isfinite(array).all() or max_error != 0.0:
        raise ValueError('pi3 loader differs from the expected Lanczos resize')
    A = half_pixel_resize_matrix((resolution, resolution), (out_w, out_h))
    metadata = {'shape': list(tensors.shape), 'dtype': str(tensors.dtype), 'reference_index': 0,
                'normalization': 'unit_range_[0,1]; ImageNet mean/std applied inside the network',
                'upstream_processor': f'pi3.utils.basic.load_images_as_tensor(PIXEL_LIMIT={PIXEL_LIMIT})',
                'resize': 'PIL Lanczos, pixel centers aligned (half-pixel map)',
                'model_input_hw': [out_h, out_w], 'input_hw': [resolution, resolution],
                'pixel_transforms': [A.tolist() for _ in sequence.paths],
                'canonical_pixel_transforms': [np.eye(3).tolist() for _ in sequence.paths],
                'normalization_check_max_abs_error': max_error,
                'view_tensor_sha256': view_hashes(array)}
    upstream = {'images': tensors, 'model_from_input': A, 'input_hw': (resolution, resolution)}
    return upstream, tensors, metadata


def implementation_flags():
    """Which optional kernels the pinned code selected (pure PyTorch expected)."""
    from pi3.models.layers import pos_embed, attention
    from pi3.models.dinov2.layers import attention as dino_attention, block as dino_block
    return {'rope2d': f'{pos_embed.RoPE2D.__module__}.{pos_embed.RoPE2D.__name__}',
            'xformers_decoder_attention': bool(attention.XFORMERS_AVAILABLE),
            'xformers_encoder_attention': bool(dino_attention.XFORMERS_AVAILABLE),
            'xformers_encoder_block': bool(dino_block.XFORMERS_AVAILABLE)}


def load_network(root, lock, device):
    """Strict local load of the locked checkpoint into the official class."""
    package_root = activate_source(root, lock, NAME)
    directory, config = verify_checkpoint(root, lock, NAME, EXPECTED_CONFIG)
    import pi3.models.pi3 as module
    require_module_from(module, package_root)
    flags = implementation_flags()
    if flags['rope2d'] != 'pi3.models.layers.pos_embed.RoPE2D' or any(
            flags[k] for k in flags if k.startswith('xformers')):
        raise ValueError(f'Unexpected pi3 kernel selection: {flags}')
    with no_hub_downloads():
        model = module.Pi3(**config)
        strict_load_safetensors(model, directory/lock['models'][NAME]['weights_file'])
    return model.eval().to(device)


def predict(model, upstream, tensors, device, precision='fp32'):
    """Raw network outputs; the wrapper record holds only the adapter's pixel map."""
    import torch
    check_precision(device, precision)
    with torch.inference_mode():
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=precision == 'bf16'):
            native = model(upstream['images'][None].to(device))
        raw = tensor_arrays(native)
    wrapped = {'adapter/model_from_input': np.asarray(upstream['model_from_input'], dtype=np.float64),
               'adapter/input_hw': np.asarray(upstream['input_hw'], dtype=np.int64)}
    return raw, wrapped


def rebase_to_view0(camera_to_world):
    """world_to_camera_i expressed with input view 0's camera as the world frame."""
    c2w = np.asarray(camera_to_world, dtype=np.float64)
    return np.linalg.inv(c2w) @ c2w[0]


def canonical_geometry(raw, wrapped, num_views):
    local = raw['raw/local_points'][0]
    c2w = raw['raw/camera_poses'][0]
    A = wrapped['adapter/model_from_input']
    input_hw = tuple(int(v) for v in wrapped['adapter/input_hw'])
    if local.ndim != 4 or local.shape[0] != num_views or local.shape[-1] != 3 or c2w.shape != (num_views, 4, 4):
        raise ValueError('Unexpected pi3 output shapes')
    points = np.stack([resample_to_input_grid(view, A, input_hw) for view in local])
    K = np.stack([np.linalg.inv(A) @ fit_pinhole(view)[0] for view in local])
    return {'points_camera': points, 'depth_camera_z': points[..., 2], 'intrinsics': K,
            'world_to_camera': rebase_to_view0(c2w)}
