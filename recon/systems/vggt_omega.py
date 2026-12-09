"""RGB-only (track R) adapter for VGGT-Omega (facebookresearch/vggt-omega), 1B-416 reproduction checkpoint.

Source: facebookresearch/vggt-omega at the locked revision, unmodified. The
authors designate ``vggt_omega_1b_416_reproduce.pt`` as the reference
checkpoint for comparisons; it runs at image_resolution 416.

Conventions (pinned source):
- input: official ``load_and_preprocess_images(mode='balanced',
  image_resolution=416, patch_size=16)``. For 518-square inputs: no aspect
  crop, PIL bicubic resize to 416 x 416 (pixel centres aligned), values in
  [0, 1]; ResNet mean/std is applied inside the aggregator. The adapter checks
  the upstream tensor bit-exactly against an independent resize.
- precision: the official constructor flag ``autocast`` (default True runs
  the aggregator in bf16 on CUDA) is set to False, so the whole network runs
  in fp32 like the other systems; the heads already run with autocast off.
- the first input view is the world frame (VGGT convention: its camera token is
  distinct); ``encoding_to_camera`` gives [R|t] and K with the principal point
  at (W/2, H/2) on the 416 grid (world-to-camera).
- canonical geometry: the depth head (camera-z) is resampled to every 518
  input pixel centre with the half-pixel map, K is mapped to input pixels as
  inv(A) @ K, and points are the input-grid depth unprojected with that K.
"""
import numpy as np

from .support import (activate_source, check_precision, file_sha256, half_pixel_resize_matrix,
                                 homogeneous, no_hub_downloads, read_native_rgb, require_module_from,
                                 resample_to_input_grid, tensor_arrays, unproject_camera_z, view_hashes)

NAME = 'vggt_omega'
RESOLUTION = 416
PATCH = 16


def reference_resize(paths, size):
    from PIL import Image
    out = []
    for p in paths:
        with Image.open(p) as image:
            out.append(np.asarray(image.convert('RGB').resize(size, Image.Resampling.BICUBIC), dtype=np.float32)/255)
    return np.stack(out).transpose(0, 3, 1, 2)


def preprocess(root, lock, sequence):
    package_root = activate_source(root, lock, NAME)
    resolution = lock['resolution']
    read_native_rgb(sequence, resolution)
    import vggt_omega.utils.load_fn as load_fn
    require_module_from(load_fn, package_root)
    for path, expected in zip(sequence.paths, sequence.hashes):
        if file_sha256(path) != expected:
            raise ValueError('RGB differs from the locked input')
    tensors = load_fn.load_and_preprocess_images([str(p) for p in sequence.paths], mode='balanced',
                                                 image_resolution=RESOLUTION, patch_size=PATCH)
    if tuple(tensors.shape) != (len(sequence.paths), 3, RESOLUTION, RESOLUTION):
        raise ValueError(f'Unexpected processed image shape {tuple(tensors.shape)}')
    array = tensors.detach().cpu().numpy()
    max_error = float(np.abs(array - reference_resize(sequence.paths, (RESOLUTION, RESOLUTION))).max())
    if not np.isfinite(array).all() or max_error != 0.0:
        raise ValueError('VGGT-Omega loader differs from the expected bicubic resize')
    A = half_pixel_resize_matrix((resolution, resolution), (RESOLUTION, RESOLUTION))
    metadata = {'shape': list(tensors.shape), 'dtype': str(tensors.dtype), 'reference_index': 0,
                'normalization': 'unit_range_[0,1]; ResNet mean/std applied inside the aggregator',
                'upstream_processor': f"vggt_omega.utils.load_fn.load_and_preprocess_images(mode='balanced', image_resolution={RESOLUTION})",
                'resize': 'PIL bicubic 518 -> 416, pixel centres aligned (half-pixel map)',
                'model_input_hw': [RESOLUTION, RESOLUTION], 'input_hw': [resolution, resolution],
                'pixel_transforms': [A.tolist() for _ in sequence.paths],
                'canonical_pixel_transforms': [np.eye(3).tolist() for _ in sequence.paths],
                'normalization_check_max_abs_error': max_error, 'view_tensor_sha256': view_hashes(array)}
    upstream = {'images': tensors, 'model_from_input': A, 'input_hw': (resolution, resolution)}
    return upstream, tensors, metadata


def load_network(root, lock, device):
    import torch
    package_root = activate_source(root, lock, NAME)
    entry = lock['models'][NAME]
    from pathlib import Path
    weights = Path(root)/entry["checkpoint_dir"]/entry["weights_file"]
    if weights.stat().st_size != entry['weights_size_bytes'] or file_sha256(weights) != entry['weights_sha256']:
        raise ValueError('Checkpoint hash/length does not match the lock')
    import vggt_omega.models.vggt_omega as module
    require_module_from(module, package_root)
    with no_hub_downloads():
        model = module.VGGTOmega(autocast=False)
        state = torch.load(str(weights), map_location='cpu', weights_only=True)
        model.load_state_dict(state, strict=True)
    return model.eval().to(device)


def predict(model, upstream, tensors, device, precision='fp32'):
    import torch
    from vggt_omega.utils.pose_enc import encoding_to_camera
    check_precision(device, precision)
    if precision != 'fp32':
        raise ValueError('VGGT-Omega is supported in fp32 only (constructor autocast=False)')
    with torch.inference_mode():
        native = model(upstream['images'][None].to(device))
        raw = tensor_arrays({k: v for k, v in native.items() if k in ('depth', 'depth_conf', 'pose_enc')})
        extrinsic, intrinsic = encoding_to_camera(native['pose_enc'].float(), tuple(upstream['images'].shape[-2:]))
        wrapped = tensor_arrays({'extrinsic': extrinsic, 'intrinsic': intrinsic}, prefix='wrapper')
    wrapped['adapter/model_from_input'] = np.asarray(upstream['model_from_input'], dtype=np.float64)
    wrapped['adapter/input_hw'] = np.asarray(upstream['input_hw'], dtype=np.int64)
    return raw, wrapped


def canonical_geometry(raw, wrapped, num_views):
    depth = raw['raw/depth'][0]
    if depth.ndim == 4 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    K_model = wrapped['wrapper/intrinsic'][0].astype(np.float64)
    poses = wrapped['wrapper/extrinsic'][0]
    A = wrapped['adapter/model_from_input']
    input_hw = tuple(int(v) for v in wrapped['adapter/input_hw'])
    if depth.ndim != 3 or depth.shape[0] != num_views or K_model.shape != (num_views, 3, 3) \
            or poses.shape not in {(num_views, 3, 4), (num_views, 4, 4)}:
        raise ValueError('Unexpected VGGT-Omega output shapes')
    depth_in = np.stack([resample_to_input_grid(d[..., None], A, input_hw)[..., 0] for d in depth])
    K = np.stack([np.linalg.inv(A) @ k for k in K_model])
    points = np.stack([unproject_camera_z(d, k) for d, k in zip(depth_in, K)])
    return {'points_camera': points, 'depth_camera_z': depth_in, 'intrinsics': K,
            'world_to_camera': homogeneous(poses).astype(np.float64)}
