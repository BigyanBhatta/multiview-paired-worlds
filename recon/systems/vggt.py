"""RGB-only (track R) adapter for the standard VGGT-1B checkpoint.

Source: facebookresearch/vggt at the locked revision, unmodified. The standard
forward takes images only; it has no intrinsics argument and none is added.

Conventions (pinned source):
- input: official ``load_and_preprocess_images(mode='crop')``; values in
  [0, 1], ImageNet normalization happens inside the aggregator. For 518-square
  inputs the official resize/crop is the identity (width 518, height
  round(518/14)*14 = 518), checked bit-exactly per call;
- the first input view is the world frame by architecture (its camera token is
  distinct); ``reference_index`` 0 is therefore native, not chosen here;
- ``pose_encoding_to_extri_intri`` gives OpenCV world-to-camera [R|t] and
  K with the principal point at (W/2, H/2) in VGGT's integer-pixel grid;
- the depth head predicts camera-z depth; canonical points are the depth head
  unprojected with predicted K at integer pixel centers, as in VGGT's own
  ``depth_to_cam_coords_points``. The point head (first-camera world frame) is
  kept raw, not used for scoring.

Raw network outputs are copied before any wrapper computation; the input echo
``images`` is not stored.
"""
import numpy as np

from .support import (activate_source, check_precision, half_pixel_resize_matrix, homogeneous,
                                 no_hub_downloads, read_native_rgb, require_module_from, strict_load_safetensors,
                                 tensor_arrays, unproject_camera_z, verify_checkpoint, view_hashes)

NAME = 'vggt'
EXPECTED_CONFIG = {'embed_dim': 1024, 'img_size': 518, 'patch_size': 14}
TARGET_WIDTH = 518
PATCH = 14


def official_crop_geometry(width, height):
    """Pixel map and output size of load_and_preprocess_images(mode='crop').

    Resize to width 518 and height round(height*518/width/14)*14 with PIL bicubic
    (pixel centers aligned), then center-crop rows to 518 if taller.
    Returns (model_from_input 3x3, (out_width, out_height)).
    """
    new_height = round(height*(TARGET_WIDTH/width)/PATCH)*PATCH
    A = half_pixel_resize_matrix((width, height), (TARGET_WIDTH, new_height))
    crop = (new_height-TARGET_WIDTH)//2 if new_height > TARGET_WIDTH else 0
    A[1, 2] -= crop
    return A, (TARGET_WIDTH, min(new_height, TARGET_WIDTH))


def preprocess(root, lock, sequence):
    """Run the official VGGT loader and check it bit-exactly against the expected mapping."""
    package_root = activate_source(root, lock, NAME)
    resolution = lock['resolution']
    originals = read_native_rgb(sequence, resolution)
    import vggt.utils.load_fn as load_fn
    require_module_from(load_fn, package_root)
    tensors = load_fn.load_and_preprocess_images([str(p) for p in sequence.paths], mode='crop')
    A, (out_w, out_h) = official_crop_geometry(resolution, resolution)
    if not np.array_equal(A, np.eye(3)) or (out_w, out_h) != (resolution, resolution):
        raise ValueError('VGGT crop mapping is not the identity at the locked resolution')
    if tuple(tensors.shape) != (len(sequence.paths), 3, out_h, out_w):
        raise ValueError('Unexpected processed image shape')
    array = tensors.detach().cpu().numpy()
    expected = (np.stack(originals).astype(np.float32)/255).transpose(0, 3, 1, 2)
    max_error = float(np.abs(array-expected).max())
    if not np.isfinite(array).all() or max_error != 0.0:
        raise ValueError('VGGT loader changed pixel content/mapping beyond ToTensor scaling')
    metadata = {'shape': list(tensors.shape), 'dtype': str(tensors.dtype), 'reference_index': 0,
                'normalization': 'unit_range_[0,1]; ImageNet mean/std applied inside the aggregator',
                'upstream_processor': "vggt.utils.load_fn.load_and_preprocess_images(mode='crop')",
                'model_input_hw': [out_h, out_w],
                'pixel_transforms': [A.tolist() for _ in sequence.paths],
                'canonical_pixel_transforms': [np.eye(3).tolist() for _ in sequence.paths],
                'normalization_check_max_abs_error': max_error,
                'view_tensor_sha256': view_hashes(array)}
    return tensors, tensors, metadata


def load_network(root, lock, device):
    """Strict local load of the locked checkpoint into the official class."""
    package_root = activate_source(root, lock, NAME)
    directory, config = verify_checkpoint(root, lock, NAME, EXPECTED_CONFIG)
    import vggt.models.vggt as module
    require_module_from(module, package_root)
    with no_hub_downloads():
        model = module.VGGT(**config)
        strict_load_safetensors(model, directory/lock['models'][NAME]['weights_file'])
    return model.eval().to(device)


def predict(model, upstream, tensors, device, precision='fp32'):
    """Raw network outputs plus the official pose decoding (wrapper)."""
    import torch
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    check_precision(device, precision)
    with torch.inference_mode():
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=precision == 'bf16'):
            native = model(tensors[None].to(device))
        raw = tensor_arrays({key: value for key, value in native.items() if key != 'images'})
        extrinsic, intrinsic = pose_encoding_to_extri_intri(native['pose_enc'].float(), tuple(tensors.shape[-2:]))
        wrapped = tensor_arrays({'extrinsic': extrinsic, 'intrinsic': intrinsic}, prefix='wrapper')
    return raw, wrapped


def canonical_geometry(raw, wrapped, num_views):
    """Depth head unprojected with predicted K; world-to-camera poses (view 0 = world)."""
    depth = raw['raw/depth'][0]
    if depth.ndim == 4 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    K = wrapped['wrapper/intrinsic'][0]
    poses = wrapped['wrapper/extrinsic'][0]
    if depth.ndim != 3 or depth.shape[0] != num_views or K.shape != (num_views, 3, 3) \
            or poses.shape not in {(num_views, 3, 4), (num_views, 4, 4)}:
        raise ValueError('Unexpected VGGT output shapes')
    points = np.stack([unproject_camera_z(d, k) for d, k in zip(depth, K)])
    return {'points_camera': points, 'depth_camera_z': depth, 'intrinsics': K,
            'world_to_camera': homogeneous(poses).astype(np.float64)}
