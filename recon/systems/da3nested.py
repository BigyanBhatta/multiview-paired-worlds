"""RGB-only (track R) adapter for DA3's nested metric variant (DA3NESTED-GIANT-LARGE-1.1).

Same pinned Depth-Anything-3 source and the same preprocessing as DA3
(``base.preprocess`` for 'da3', identity at 518), so both receive
bit-identical tensors.

``NestedDepthAnything3Net.forward`` (pinned source, model/da3.py) runs:
1. ``da3``: the any-view network (a DA3 *Giant*; the existing da3 entry is
   LARGE-1.1), here with ``ref_view_strategy='first'``, no pose/K inputs, no
   Gaussian branch, camera-decoder poses; outputs camera-z depth, depth_conf,
   world-to-camera extrinsics and K;
2. ``da3_metric``: a monocular metric network applied per view (alt_start=-1),
   outputs depth and a sky map;
3. its own alignment: metric depth *= mean focal/300; one global least-squares
   scale s over confident non-sky pixels; depth *= s and translation *= s
   (in place); pixels with metric sky >= 0.3 set to a 99th-percentile depth.
   Steps 3 use torch.randperm/randint subsampling, so the adapter seeds torch
   with RNG_SEED immediately before every forward.

Raw any-view and metric outputs are copied as each branch returns, before the
in-place alignment. ``canonical_geometry`` scores the final (metric) nested
output.
"""
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import base as adapters
from .support import (activate_source, check_precision, no_hub_downloads, tensor_arrays,
                                 verify_checkpoint)

NAME = 'da3nested'
RNG_SEED = 0
MODEL_NAME = 'da3nested-giant-large'


def preprocess(root, lock, sequence):
    """Exactly the DA3 processor path (same source, same call)."""
    shim = {**lock, 'models': {'da3': lock['models'][NAME]}}
    upstream, tensors, metadata = adapters.preprocess(root, shim, 'da3', sequence)
    metadata = {**metadata, 'upstream_processor': "depth_anything_3 InputProcessor(upper_bound_resize, 518)",
                'model_input_hw': list(tensors.shape[-2:]),
                'canonical_pixel_transforms': metadata['pixel_transforms']}
    return upstream, tensors, metadata


def load_network(root, lock, device):
    """Official config factory and strict shared-storage-aware load."""
    activate_source(root, lock, NAME)
    directory, config = verify_checkpoint(root, lock, NAME)
    if config.get('model_name') != MODEL_NAME or config['config']['__object__']['name'] != 'NestedDepthAnything3Net':
        raise ValueError('Checkpoint configuration is not the nested DA3 network')
    from omegaconf import OmegaConf
    from depth_anything_3.cfg import create_object
    with no_hub_downloads():
        model = create_object(OmegaConf.create(config['config']))
        adapters.load_da3_checkpoint(model, directory/lock['models'][NAME]['weights_file'])
    import evo
    site = (Path(root)/lock['models'][NAME]['extra_site_dir']).resolve()
    if not Path(evo.__file__).resolve().is_relative_to(site):
        raise ValueError('evo was not imported from the locked extra site directory')
    return model.eval().to(device)


def _capture(module, prefix, store):
    original = module.forward

    def forward(*args, **kwargs):
        output = original(*args, **kwargs)
        store.update(tensor_arrays(output, prefix))  # copied before in-place alignment
        return output
    return patch.object(module, 'forward', forward)


def predict(model, upstream, tensors, device, precision='fp32'):
    """Raw branch outputs (pre-alignment) and the nested network's own final output."""
    import torch
    check_precision(device, precision)
    raw = {}
    with torch.inference_mode():
        torch.manual_seed(RNG_SEED)  # nested alignment subsamples randomly
        with _capture(model.da3, 'raw/anyview', raw), _capture(model.da3_metric, 'raw/metric', raw), \
                torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=precision == 'bf16'):
            output = model(tensors[None].to(device), extrinsics=None, intrinsics=None, export_feat_layers=[],
                           infer_gs=False, use_ray_pose=False, ref_view_strategy='first')
        wrapped = tensor_arrays(output, prefix='wrapper')
    if 'scale_factor' not in output or output.get('is_metric') != 1:
        raise ValueError('Nested metric alignment did not run')
    wrapped['wrapper/scale_factor'] = np.asarray(output.scale_factor, dtype=np.float64)
    wrapped['adapter/rng_seed'] = np.asarray(RNG_SEED)
    return raw, wrapped


def _geometry(depth, intrinsics, extrinsics, num_views):
    return adapters.canonical_geometry('da3', {'raw/depth': depth, 'raw/intrinsics': intrinsics,
                                               'raw/extrinsics': extrinsics}, {}, num_views)


def canonical_geometry(raw, wrapped, num_views):
    """Final nested (metric-scaled) depth with predicted K; world-to-camera poses."""
    return _geometry(wrapped['wrapper/depth'], wrapped['wrapper/intrinsics'], wrapped['wrapper/extrinsics'], num_views)
