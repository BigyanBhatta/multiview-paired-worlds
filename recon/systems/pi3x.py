"""RGB-only adapter for Pi3X (yyfz233/Pi3X).

Shares pi3's official loader and canonical point-map handling. Pi3X emits metric-scaled local points and c2w
translations; they are never rescaled. Depth, pose and ray conditioning are all switched off (explicit all-false
masks), and hooks make any conditioning branch fail loudly.
"""
from unittest.mock import patch
import numpy as np

from . import pi3 as base
from .support import (activate_source, verify_checkpoint, require_module_from,
    no_hub_downloads, strict_load_safetensors, check_precision, tensor_arrays)

NAME = 'pi3x'
EXPECTED_CONFIG = {'ckpt': None, 'use_multimodal': True}


def preprocess(root, lock, sequence):
    # Same pinned source and loader, with an explicit temporary lock alias.
    alias = {**lock, 'models': {'pi3': lock['models'][NAME]}}
    upstream, tensors, metadata = base.preprocess(root, alias, sequence)
    metadata['adapter'] = NAME
    metadata['conditioning'] = 'RGB_only'
    return upstream, tensors, metadata


def load_network(root, lock, device):
    package_root = activate_source(root, lock, NAME)
    directory, config = verify_checkpoint(root, lock, NAME, EXPECTED_CONFIG)
    import pi3.models.pi3x as module
    require_module_from(module, package_root)
    flags = base.implementation_flags()
    if flags['rope2d'] != 'pi3.models.layers.pos_embed.RoPE2D' or any(flags[k] for k in flags if k.startswith('xformers')):
        raise ValueError(f'Unexpected kernel selection: {flags}')
    with no_hub_downloads():
        model = module.Pi3X(**config)
        strict_load_safetensors(model, directory/lock['models'][NAME]['weights_file'])
    return model.eval().to(device)


def predict(model, upstream, tensors, device, precision='fp32'):
    import torch
    check_precision(device, precision)
    if set(upstream) != {'images', 'model_from_input', 'input_hw'}:
        raise ValueError('Only the RGB processor fields may enter Pi3X')
    images = upstream['images'][None].to(device)
    n = images.shape[1]
    masks = torch.zeros((1, n), dtype=torch.bool, device=device)
    kwargs = dict(with_prior=False, mask_add_depth=masks.clone(),
                  mask_add_pose=masks.clone(), mask_add_ray=masks.clone())

    def refuse(name):
        def hook(module, args):
            raise RuntimeError(f'{name} conditioning entered RGB-only execution')
        return hook
    # Pose blocks can be called only if a pose mask is true; verify at encode.
    original_encode = model.encode

    def encode(*args, **kw):
        if kw['depths'] is not None or kw['poses'] is not None or kw['rays'] is not None:
            raise RuntimeError('Unexpected extra information in the RGB-only encoder')
        if kw['mask_add_depth'].any() or kw['mask_add_pose'].any() or kw['mask_add_ray'].any():
            raise RuntimeError('Depth/pose/ray masks must be all false')
        return original_encode(*args, **kw)
    hooks = [model.ray_embed.register_forward_pre_hook(refuse('Ray')),
             model.depth_encoder.register_forward_pre_hook(refuse('Depth'))]
    try:
        with torch.inference_mode(), patch.object(model, 'encode', encode):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=precision == 'bf16'):
                native = model(images, **kwargs)
            raw = tensor_arrays(native)
    finally:
        for hook in hooks:
            hook.remove()
    wrapped = {'adapter/model_from_input': np.asarray(upstream['model_from_input'], dtype=np.float64),
               'adapter/input_hw': np.asarray(upstream['input_hw'], dtype=np.int64)}
    return raw, wrapped


canonical_geometry = base.canonical_geometry
implementation_flags = base.implementation_flags
