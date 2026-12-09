"""RGB-only entry points for the reconstruction systems: dispatch, DA3 and MapAnything.

Every system exposes preprocess / load_network / predict / canonical_geometry. DA3 and MapAnything are implemented
here; the others live in their own modules (systems.<name>). Imports of upstream code and torch are lazy. Inputs
must be square images at the locked resolution (518).
"""
from dataclasses import dataclass
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
import hashlib
import json
import os
import subprocess
import sys
import numpy as np
from PIL import Image


SYSTEMS = ['vggt', 'vggt_omega', 'pi3', 'pi3x', 'mapanything', 'da3', 'da3nested', 'fast3r']
EXTERNAL_MODELS = {'vggt', 'vggt_omega', 'pi3', 'pi3x', 'da3nested', 'fast3r'}


def _external(name):
    import importlib
    return importlib.import_module(f'systems.{name}')


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class RGBSequence:
    sequence_id: str
    assembly_group: str
    paths: tuple[Path, ...]
    hashes: tuple[str, ...]
    reference_index: int = 0


def load_rgb_sequence(dataset, sequence_id):
    """Read only the RGB manifest and RGB files; never open evaluation data."""
    dataset = Path(dataset).resolve()
    manifest = json.loads((dataset/'sequences.json').read_text())
    if manifest.get('schema_version') != 1 or manifest.get('track') != 'R':
        raise ValueError('Expected an R-track RGB manifest, schema version 1')
    matches = [row for row in manifest['sequences'] if row['sequence_id'] == sequence_id]
    if len(matches) != 1:
        raise ValueError('Sequence must exist exactly once')
    row = matches[0]
    allowed = {'sequence_id', 'assembly_group', 'split', 'images', 'image_sha256', 'reference_index'}
    if set(row)-allowed:
        raise ValueError(f'Unsupported sequence fields: {sorted(set(row)-allowed)}')
    if row.get('reference_index') != 0 or not 1 <= len(row['images']) <= 8:
        raise ValueError('Initial adapter requires 1–8 images and reference index 0')
    if len(row['images']) != len(row['image_sha256']):
        raise ValueError('Image/hash count mismatch')
    paths = []
    for name, expected in zip(row['images'], row['image_sha256']):
        relative = Path(name)
        path = (dataset/relative).resolve()
        if relative.is_absolute() or not path.is_relative_to(dataset/'rgb') or path.suffix.lower() not in {'.png', '.jpg', '.jpeg'}:
            raise ValueError('R-track image must be inside the dataset RGB directory')
        if file_sha256(path) != expected:
            raise ValueError(f'RGB hash mismatch: {name}')
        paths.append(path)
    return RGBSequence(sequence_id, row['assembly_group'], tuple(paths), tuple(row['image_sha256']))


def verify_source(root, relative, revision):
    path = Path(root)/relative
    head = subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(path), 'status', '--porcelain', '--untracked-files=no'], text=True).strip()
    if head != revision or dirty:
        raise ValueError(f'Upstream source must match its clean locked revision: {relative}')
    return path


def activate_sources(root, lock, name):
    root = Path(root).resolve()
    config = lock['models'][name]
    path = verify_source(root, config['source_dir'], config['source_revision'])
    sys.path.insert(0, str(path if name == 'mapanything' else path/'src'))
    if name == 'mapanything':
        verify_source(root, config['encoder_source_dir'], config['encoder_source_revision'])
    # All caches remain within this project. Model loading is local-only.
    os.environ['HF_HOME'] = str(root/'.cache/huggingface')
    os.environ['TORCH_HOME'] = str(root/'.cache/torch')
    os.environ['HF_HUB_OFFLINE'] = '1'


def preprocess(root, lock, name, sequence):
    """Run the actual pinned upstream processor and validate its pixel mapping."""
    if name in EXTERNAL_MODELS:
        return _external(name).preprocess(root, lock, sequence)
    import torch
    activate_sources(root, lock, name)
    resolution = lock['resolution']
    originals = []
    for path in sequence.paths:
        with Image.open(path) as image:
            if image.getexif().get(274, 1) != 1:
                raise ValueError('EXIF orientation needs a separately validated coordinate mapping')
            rgb = np.array(image.convert('RGB'))
        if rgb.shape != (resolution, resolution, 3):
            raise ValueError('Initial adapter accepts only native-resolution square RGB images')
        originals.append(rgb)
    if name == 'mapanything':
        from mapanything.utils.image import load_images
        upstream = load_images([str(p) for p in sequence.paths], resolution_set=resolution,
                               norm_type='dinov2', verbose=False)
        if len(upstream) != len(sequence.paths):
            raise ValueError('Upstream loader silently dropped an image')
        tensors = torch.cat([view['img'] for view in upstream], dim=0)
    elif name == 'da3':
        from depth_anything_3.utils.io.input_processor import InputProcessor
        tensors, poses, intrinsics = InputProcessor()(
            [str(p) for p in sequence.paths], extrinsics=None, intrinsics=None,
            process_res=resolution, process_res_method='upper_bound_resize',
            sequential=True, num_workers=1)
        if poses is not None or intrinsics is not None:
            raise ValueError('RGB preprocessing unexpectedly returned geometric inputs')
        upstream = tensors
    else:
        raise ValueError(f'Unknown model: {name}')
    if tuple(tensors.shape) != (len(sequence.paths), 3, resolution, resolution):
        raise ValueError('Unexpected processed image shape')
    array = tensors.detach().cpu().numpy()
    mean = np.array([.485, .456, .406], dtype=np.float32)
    std = np.array([.229, .224, .225], dtype=np.float32)
    expected = ((np.stack(originals).astype(np.float32)/255-mean)/std).transpose(0, 3, 1, 2)
    max_error = float(np.abs(array-expected).max())
    if not np.isfinite(array).all() or max_error > 5e-7:
        raise ValueError('Processor changed pixel content/mapping beyond the checked normalization')
    metadata = {'shape': list(tensors.shape), 'dtype': str(tensors.dtype),
                'reference_index': 0, 'normalization': 'ImageNet_mean_std',
                'pixel_transforms': [np.eye(3).tolist() for _ in sequence.paths],
                'normalization_check_max_abs_error': max_error,
                'view_tensor_sha256': [hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest() for a in array]}
    return upstream, tensors, metadata


def verify_checkpoint(root, lock, name):
    config = lock['models'][name]
    directory = Path(root)/config['checkpoint_dir']
    weights = directory/config['weights_file']
    if weights.stat().st_size != config['weights_size_bytes'] or file_sha256(weights) != config['weights_sha256']:
        raise ValueError('Checkpoint hash/length does not match the lock')
    if file_sha256(directory/'config.json') != config['config_sha256']:
        raise ValueError('Checkpoint configuration does not match the lock')
    return directory


@contextmanager
def pinned_dinov2(root, config):
    """Redirect only UniCeption's unpinned Torch Hub call to the pinned local code."""
    import torch
    original = torch.hub.load
    def local_load(repo, entry, *args, **kwargs):
        if repo != 'facebookresearch/dinov2' or kwargs.get('pretrained', True):
            raise RuntimeError('Unregistered Torch Hub access or redundant encoder weight download')
        return original(str(Path(root)/config['encoder_source_dir']), entry, *args,
                        source='local', pretrained=False)
    with patch.object(torch.hub, 'load', local_load):
        yield


def load_network(root, lock, name, device):
    """Strictly load the locked checkpoint. No network or random-weight fallback."""
    if name in EXTERNAL_MODELS:
        return _external(name).load_network(root, lock, device)
    import torch
    activate_sources(root, lock, name)
    directory = verify_checkpoint(root, lock, name)
    if name == 'mapanything':
        from mapanything.models import MapAnything
        from importlib.metadata import version
        if version('uniception') != lock['models'][name]['uniception_version']:
            raise ValueError('UniCeption version differs from the lock')
        with pinned_dinov2(root, lock['models'][name]):
            model = MapAnything.from_pretrained(str(directory), local_files_only=True, strict=True)
    else:
        from omegaconf import OmegaConf
        from depth_anything_3.cfg import create_object
        config = json.loads((directory/'config.json').read_text())
        model = create_object(OmegaConf.create(config['config']))
        load_da3_checkpoint(model, directory/lock['models'][name]['weights_file'])
    model = model.eval().to(device)
    return model


def load_da3_checkpoint(model, filename):
    """Strict shared-storage-aware load in the official API's model namespace.

    DualDPT shares one LayerNorm across auxiliary levels. Safetensors stores
    shared parameters once; load_file + load_state_dict would incorrectly
    report their aliases as missing. load_model checks actual shared storage
    and still rejects genuinely missing or unexpected parameters.
    """
    import torch
    from safetensors.torch import load_model
    wrapper = torch.nn.Module()
    wrapper.add_module('model', model)
    load_model(wrapper, str(filename), strict=True, device='cpu')


def tensor_arrays(value, prefix='raw'):
    """Copy tensor leaves so wrapper mutation cannot overwrite the raw record."""
    import torch
    result = {}
    if isinstance(value, torch.Tensor):
        array = value.detach().cpu()
        if array.dtype == torch.bfloat16:
            array = array.float()  # NumPy has no portable bfloat16 dtype.
        result[prefix] = array.numpy().copy()
    elif isinstance(value, dict):
        for key, child in value.items():
            result.update(tensor_arrays(child, f'{prefix}/{key}'))
    elif isinstance(value, (tuple, list)):
        for i, child in enumerate(value):
            result.update(tensor_arrays(child, f'{prefix}/{i}'))
    return result


def predict(model, name, upstream, tensors, device, precision='fp32'):
    """Return immutable raw outputs plus documented, unmasked wrapper outputs."""
    if name in EXTERNAL_MODELS:
        return _external(name).predict(model, upstream, tensors, device, precision)
    import torch
    if precision not in {'fp32', 'bf16'} or (precision == 'bf16' and device.type != 'cuda'):
        raise ValueError('Use fp32 on CPU; bf16 is supported only on a compatible GPU')
    if precision == 'bf16' and not torch.cuda.is_bf16_supported():
        raise ValueError('Requested bf16 is not supported; no silent precision fallback')
    # MapAnything's module import enables TF32 globally. Apply the experiment
    # policy after imports/model construction, immediately before inference.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    raw = {}
    with torch.inference_mode():
        if name == 'mapanything':
            original = model.forward
            def capture(*args, **kwargs):
                output = original(*args, **kwargs)
                raw.update(tensor_arrays(output))
                return output
            with patch.object(model, 'forward', capture):
                try:
                    wrapper = model.infer(upstream, memory_efficient_inference=True, minibatch_size=1,
                        use_amp=precision != 'fp32', amp_dtype=precision,
                        apply_mask=False, mask_edges=False, apply_confidence_mask=False,
                        use_multiview_confidence=False, ignore_calibration_inputs=True,
                        ignore_depth_inputs=True, ignore_pose_inputs=True,
                        ignore_depth_scale_inputs=True, ignore_pose_scale_inputs=True)
                finally:
                    model._restore_original_geometric_input_config()
            output = tensor_arrays(wrapper, prefix='wrapper')
        else:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=precision == 'bf16'):
                native = model(tensors[None].to(device), extrinsics=None, intrinsics=None,
                               export_feat_layers=[], infer_gs=False, use_ray_pose=False,
                               ref_view_strategy='first')
            raw = tensor_arrays(native)
            output = {}  # No high-level pose alignment/export wrapper is executed.
    return raw, output


def canonical_geometry(name, raw, wrapped, num_views):
    """Preserve native geometry; use predicted calibration only for DA3 depth."""
    if name in EXTERNAL_MODELS:
        return _external(name).canonical_geometry(raw, wrapped, num_views)
    if name == 'mapanything':
        points = np.stack([wrapped[f'wrapper/{i}/pts3d_cam'][0] for i in range(num_views)])
        K = np.stack([wrapped[f'wrapper/{i}/intrinsics'][0] for i in range(num_views)])
        c2w = np.stack([wrapped[f'wrapper/{i}/camera_poses'][0] for i in range(num_views)])
        return {'points_camera': points, 'depth_camera_z': points[..., 2],
                'intrinsics': K, 'world_to_camera': np.linalg.inv(c2w)}
    depth = raw['raw/depth'][0]
    if depth.ndim == 4 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if depth.ndim != 3 or depth.shape[0] != num_views:
        raise ValueError('Unexpected DA3 depth shape')
    K = raw['raw/intrinsics'][0]
    poses = raw['raw/extrinsics'][0]
    if K.shape != (num_views, 3, 3) or poses.shape not in {(num_views, 3, 4), (num_views, 4, 4)}:
        raise ValueError('Unexpected DA3 camera shapes')
    if poses.shape[-2] == 3:
        poses = np.concatenate([poses, np.tile([[[0., 0., 0., 1.]]], (num_views, 1, 1))], axis=1)
    yy, xx = np.mgrid[:depth.shape[1], :depth.shape[2]]
    pixels = np.column_stack([xx.ravel(), yy.ravel()])
    points = []
    for image_depth, intrinsic in zip(depth, K):
        flat = image_depth.ravel()
        valid = np.isfinite(flat) & (flat > 0)
        cloud = np.full((len(flat), 3), np.nan)
        cloud[valid] = unproject(pixels[valid], flat[valid], intrinsic, convention='camera_z')
        points.append(cloud.reshape(*image_depth.shape, 3))
    return {'points_camera': np.stack(points), 'depth_camera_z': depth,
            'intrinsics': K, 'world_to_camera': poses}


# ---------------------------------------------------------------- pinhole geometry (x right, y down, z forward)
def calibration(K):
    K = np.asarray(K, dtype=np.float64)
    if K.shape != (3, 3) or not np.isfinite(K).all():
        raise ValueError('K must be finite with shape (3, 3)')
    if not np.allclose(K[2], [0, 0, 1]) or K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError('Invalid pinhole intrinsics')
    if not np.isclose(K[1, 0], 0):
        raise ValueError('Expected upper triangular intrinsics')
    return K


def unproject(pixels, depths, K, *, convention):
    """Camera-frame points from pixel centres (top-left centre is (0, 0)). The depth convention must be explicit."""
    pixels = np.asarray(pixels, dtype=np.float64)
    if pixels.ndim != 2 or pixels.shape[1] != 2 or not np.isfinite(pixels).all():
        raise ValueError('pixels must be finite N x 2')
    depths = np.asarray(depths, dtype=np.float64)
    if depths.shape != (len(pixels),) or not np.isfinite(depths).all():
        raise ValueError(f'depths must be finite with shape {(len(pixels),)}')
    if np.any(depths <= 0):
        raise ValueError('Depth must be positive')
    rays = np.linalg.solve(calibration(K), np.column_stack([pixels, np.ones(len(pixels))]).T).T
    if convention == 'ray_distance':
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    elif convention != 'camera_z':
        raise ValueError('convention must be camera_z or ray_distance')
    return rays * depths[:, None]
