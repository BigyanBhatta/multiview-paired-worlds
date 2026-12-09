"""RGB-only (track R) adapter for Fast3R (facebookresearch/fast3r, jedyang97/Fast3R_ViT_Large_512).

Source: facebookresearch/fast3r at the locked revision, unmodified. Every view
passes through one fused decoder; a global head predicts every view's points
in input view 0's camera frame (``pts3d_in_other_view``) and a local head
predicts each view's points in its own frame (``pts3d_local``).

Coordinate contract:
- Preprocessing is the upstream ``fast3r.dust3r.utils.image.load_images(size=512,
  square_ok=False)``: PIL resize of the long side to 512, centre crop to
  multiples of 16; a square image is cropped to 4:3 (518 -> 512 x 512 ->
  512 x 384, rows 64-447 of the resized image). The upstream tensor must
  equal the independent re-implementation (``upstream_geometry``,
  ``reference_tensor``) exactly.
- Original pixels the crop removed receive NaN, never extrapolated. Kept
  pixels are sampled bilinearly from the processed grid with the half-pixel
  map u' = s(u + 0.5) - 0.5 - x0.
- Reference geometry is the global head itself: by Fast3R's construction its
  view-0 points are camera-frame points of input view 0, so readouts on the
  reference view involve no pose estimate.
- Auxiliary views: camera-frame points = inv(c2w_i) @ global points, with
  c2w_i from the upstream ``estimate_camera_poses`` (RANSAC-PnP,
  focal from the view-0 global head, niter_PnP = 100, as in the upstream
  README). World = the global frame, so world_to_camera[0] = I by
  construction.
- Intrinsics: upstream focal with principal point (W/2, H/2) in processed
  pixels (upstream convention), mapped to input pixels as inv(A) @ K.
- **Stochastic upstream inference.** With ``random_image_idx_embedding``
  (true in the checkpoint config) Fast3R draws view-index embeddings from
  torch's global generator on every forward pass. The runner seeds torch
  with the plan seed before every case, so both worlds of a pair receive the
  same draws; repeat calls with one seed are bit-identical.
- **Precision.** fp32 is requested as upstream's string '32' (torch.float32,
  as in the upstream README, silently enables fp16 autocast on CUDA). Even
  then, upstream's fusion-transformer attention runs in bf16 on CUDA by
  design (hard-coded autocast around flash attention; fp32 on CPU). The
  adapter does not alter upstream code, so GPU runs use the released system's
  native mixed precision; GPU vs CPU is therefore ~1-3% relative in points
  rather than ~1e-6, and is reported, not asserted.
- One training-only import is shimmed: ``pl_bolts`` (a learning-rate
  scheduler imported at module level by the upstream Lightning module, whose
  pinned release is incompatible with Lightning 2.5). The stub raises if it
  is ever called; inference never calls it.
"""
import sys
import types

import numpy as np

from PIL import Image

from .support import (activate_source, check_precision, file_sha256, no_hub_downloads, read_native_rgb,
                      require_module_from, verify_checkpoint, view_hashes)

NAME = 'fast3r'
NITER_PNP = 100
FOCAL_METHOD = 'first_view_from_global_head'


def upstream_geometry(width, height, size=512, square_ok=False, patch_size=16):
    """Replicate dust3r load_images' resize/crop arithmetic (size != 224 branch).

    Returns the resized size, the integer crop box actually applied by
    PIL.Image.crop (which rounds a float box with Python round) and the 3x3
    map A from original pixel centres to processed pixel centres.
    """
    if size == 224:
        raise ValueError('Only the long-side (size != 224) branch is supported')
    S = max(width, height)
    resized = tuple(int(round(x*size/S)) for x in (width, height))
    W, H = resized
    cx, cy = W//2, H//2
    halfw = ((2*cx)//patch_size)*patch_size/2
    halfh = ((2*cy)//patch_size)*patch_size/2
    if not square_ok and W == H:
        halfh = 3*halfw/4
    box = tuple(int(round(v)) for v in (cx-halfw, cy-halfh, cx+halfw, cy+halfh))
    sx, sy = W/width, H/height
    A = np.array([[sx, 0., (sx-1)/2-box[0]], [0., sy, (sy-1)/2-box[1]], [0., 0., 1.]])
    return {'resized_size_wh': [W, H], 'crop_box_ltrb': list(box),
            'processed_size_wh': [box[2]-box[0], box[3]-box[1]],
            'interpolation': 'LANCZOS' if S > size else 'BICUBIC',
            'scale_xy': [sx, sy], 'pixel_transform': A}


def reference_tensor(path, geometry):
    """Independent re-implementation of the upstream pixels (for equality)."""
    with Image.open(path) as image:
        rgb = image.convert('RGB')
        interpolation = getattr(Image, geometry['interpolation'])
        rgb = rgb.resize(tuple(geometry['resized_size_wh']), interpolation)
        rgb = rgb.crop(tuple(geometry['crop_box_ltrb']))
        array = np.asarray(rgb, dtype=np.float32)/255.
    return ((array-.5)/.5).transpose(2, 0, 1)


def _shim_training_imports():
    """Stub the training-only pl_bolts scheduler import (see module docstring)."""
    def blocked(*args, **kwargs):
        raise RuntimeError('pl_bolts is a training-only dependency and is not available in the Fast3R adapter')
    for name in ('pl_bolts', 'pl_bolts.optimizers', 'pl_bolts.optimizers.lr_scheduler'):
        existing = sys.modules.get(name)
        if existing is not None and not getattr(existing, '_adapter_stub', False):
            raise ValueError(f'{name} is already imported from {getattr(existing, "__file__", "?")}; refusing to shadow it')
        module = types.ModuleType(name); module._adapter_stub = True
        sys.modules[name] = module
    sys.modules['pl_bolts.optimizers.lr_scheduler'].LinearWarmupCosineAnnealingLR = blocked


def activate(root, lock):
    package_root = activate_source(root, lock, NAME)
    _shim_training_imports()
    return package_root


def crop_aware_sample(field, A, input_hw):
    """Bilinear sample of a processed-grid field at every input pixel centre; NaN outside the crop.

    A maps input pixel centres to processed pixel centres (axis-aligned). An
    input pixel whose mapped centre falls outside [-0.5, n - 0.5] on either
    axis lies in the cropped-away region and is NaN; inside, coordinates are
    clamped to [0, n - 1] (at most half a pixel at the border).
    """
    field = np.asarray(field, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64)
    h, w = field.shape[:2]
    H, W = input_hw
    x = A[0, 0]*np.arange(W) + A[0, 2]
    y = A[1, 1]*np.arange(H) + A[1, 2]
    keep_x = (x >= -.5) & (x <= w - .5)
    keep_y = (y >= -.5) & (y <= h - .5)

    def axis(c, n):
        c = np.clip(c, 0, n - 1); lo = np.floor(c).astype(int); hi = np.minimum(lo + 1, n - 1)
        return lo, hi, c - lo
    x0, x1, wx = axis(x, w)
    y0, y1, wy = axis(y, h)
    top = field[y0][:, x0]*(1 - wx)[None, :, None] + field[y0][:, x1]*wx[None, :, None]
    bottom = field[y1][:, x0]*(1 - wx)[None, :, None] + field[y1][:, x1]*wx[None, :, None]
    out = top*(1 - wy)[:, None, None] + bottom*wy[:, None, None]
    out[~keep_y] = np.nan
    out[:, ~keep_x] = np.nan
    return out


def preprocess(root, lock, sequence):
    """Run the pinned upstream loader on the locked RGB paths; verify pixels and the pixel map."""
    package_root = activate(root, lock)
    resolution = lock['resolution']
    read_native_rgb(sequence, resolution)  # native square RGB, plain EXIF orientation
    from fast3r.dust3r.utils import image as upstream_image
    require_module_from(upstream_image, package_root)
    for path, expected in zip(sequence.paths, sequence.hashes):
        if file_sha256(path) != expected:
            raise ValueError('RGB differs from the locked input')
    views = upstream_image.load_images([str(p) for p in sequence.paths], size=512, square_ok=False, verbose=False)
    if len(views) != len(sequence.paths):
        raise ValueError('Upstream loader dropped an image')
    for view in views:  # metadata only: upstream's slow-encoder debug print (> 20 s, e.g. on CPU) reads these keys
        view['dataset'], view['label'] = 'paired_worlds', sequence.sequence_id
    geometry = upstream_geometry(resolution, resolution, size=512, square_ok=False, patch_size=16)
    W, H = geometry['processed_size_wh']
    array = np.stack([v['img'][0].numpy() for v in views])
    if array.shape != (len(views), 3, H, W) or any(list(v['true_shape'][0]) != [H, W] for v in views):
        raise ValueError('Unexpected processed image shape')
    expected = np.stack([reference_tensor(p, geometry) for p in sequence.paths])
    max_error = float(np.abs(array - expected).max())
    if not np.isfinite(array).all() or max_error != 0.0:
        raise ValueError('Fast3R loader differs from the expected resize/crop')
    A = geometry['pixel_transform']
    metadata = {'shape': list(array.shape), 'reference_index': 0,
                'upstream_processor': 'fast3r.dust3r.utils.image.load_images(size=512, square_ok=False)',
                'resize': f"PIL {geometry['interpolation']} to {geometry['resized_size_wh']}, crop {geometry['crop_box_ltrb']}",
                'normalization': '(x - 0.5)/0.5', 'model_input_hw': [H, W], 'input_hw': [resolution, resolution],
                'pixel_transforms': [A.tolist() for _ in views],
                'canonical_pixel_transforms': [np.eye(3).tolist() for _ in views],
                'cropped_input_rows_nan': True,
                'normalization_check_max_abs_error': max_error, 'view_tensor_sha256': view_hashes(array)}
    upstream = {'views': views, 'model_from_input': A, 'input_hw': (resolution, resolution)}
    return upstream, array, metadata


def load_network(root, lock, device):
    """Strict local load of the locked checkpoint into the official class."""
    package_root = activate(root, lock)
    directory, config = verify_checkpoint(root, lock, NAME)
    import fast3r.models.fast3r as module
    require_module_from(module, package_root)
    if config['decoder_args'].get('attn_implementation') != 'flash_attention':
        raise ValueError('Unexpected attention configuration')
    with no_hub_downloads():
        model = module.Fast3R.from_pretrained(str(directory), local_files_only=True)
    from safetensors.torch import load_file
    state = load_file(str(directory/lock['models'][NAME]['weights_file']), device='cpu')
    own = model.state_dict(keep_vars=True)
    # The DPT heads alias scratch.layer{1..4}_rn as scratch.layer_rn.{0..3}; safetensors stores shared tensors once.
    stored = {own[k].data_ptr() for k in state if k in own}
    aliases_ok = all(own[k].data_ptr() in stored for k in set(own) - set(state))
    if set(state) - set(own) or not aliases_ok or any(not np.array_equal(own[k].detach().cpu().numpy(), state[k].numpy()) for k in state):
        raise ValueError('Loaded parameters differ from the locked safetensors file')
    return model.eval().to(device)


def predict(model, upstream, tensors, device, precision='fp32'):
    """Raw upstream outputs plus the upstream pose estimate (no truth)."""
    import torch
    check_precision(device, precision)
    from fast3r.dust3r.inference_multiview import inference
    from fast3r.models.multiview_dust3r_module import MultiViewDUSt3RLitModule
    # Upstream maps its `dtype` argument to an autocast setting: only the string '32' disables autocast. Passing
    # torch.float32 (as in the upstream README) matches no branch and leaves autocast ON at its default dtype
    # (float16 on CUDA, bfloat16 on CPU). fp32 therefore requires '32'.
    dtype = torch.bfloat16 if precision == 'bf16' else '32'
    # Two identical passes, keeping the second: the first CUDA call in a process was not bit-repeatable (kernel
    # selection). The CPU generator state (source of the random view-index draws) is restored between passes, so
    # the kept pass uses exactly the draws implied by the runner's per-case seed.
    state = torch.get_rng_state()
    with torch.inference_mode():
        inference(upstream['views'], model, device, dtype=dtype, verbose=False)
        torch.set_rng_state(state)
        output = inference(upstream['views'], model, device, dtype=dtype, verbose=False)
    preds = output['preds']
    poses, focals = MultiViewDUSt3RLitModule.estimate_camera_poses(preds, niter_PnP=NITER_PNP,
                                                                   focal_length_estimation_method=FOCAL_METHOD)
    raw = {}
    for key in ('pts3d_in_other_view', 'pts3d_local', 'conf', 'conf_local'):
        raw[f'raw/{key}'] = np.stack([p[key][0].float().cpu().numpy() for p in preds])
    raw['raw/pnp_camera_to_world'] = np.stack([np.asarray(p, dtype=np.float64) for p in poses[0]])
    raw['raw/pnp_focal'] = np.asarray([np.nan if f is None else float(f) for f in focals[0]], dtype=np.float64)
    wrapped = {'adapter/model_from_input': np.asarray(upstream['model_from_input'], dtype=np.float64),
               'adapter/input_hw': np.asarray(upstream['input_hw'], dtype=np.int64)}
    return raw, wrapped


def canonical_geometry(raw, wrapped, num_views):
    world = raw['raw/pts3d_in_other_view'].astype(np.float64)
    c2w = raw['raw/pnp_camera_to_world']
    focal = raw['raw/pnp_focal']
    A = wrapped['adapter/model_from_input']
    input_hw = tuple(int(v) for v in wrapped['adapter/input_hw'])
    if world.ndim != 4 or world.shape[0] != num_views or world.shape[-1] != 3 or c2w.shape != (num_views, 4, 4):
        raise ValueError('Unexpected Fast3R output shapes')
    h, w = world.shape[1:3]
    w2c = np.linalg.inv(c2w)
    w2c[0] = np.eye(4)  # world = global frame = input view 0's camera frame (Fast3R construction)
    camera = np.einsum('vij,vhwj->vhwi', w2c[:, :3, :3], world) + w2c[:, None, None, :3, 3]
    points = np.stack([crop_aware_sample(view, A, input_hw) for view in camera])
    K = []
    for f in focal:
        K_model = np.array([[f, 0., w/2], [0., f, h/2], [0., 0., 1.]])
        K.append(np.linalg.inv(A) @ K_model)
    return {'points_camera': points, 'depth_camera_z': points[..., 2], 'intrinsics': np.stack(K),
            'world_to_camera': w2c}
