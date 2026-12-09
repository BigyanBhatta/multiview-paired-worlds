"""Run one reconstruction system on one rendered dataset (RGB only, fp32, no truth read).

Usage: python recon/run_model.py renders/sweep-desk-abo/r3-default --model vggt [--seed 0] [--device cuda:0] \
           [--out outputs/recon]

Every layout of the dataset is run in both worlds under two conditions: high_parallax (all four images, camera 1
first) and duplicate_reference (camera 1's image four times; the validity control, whose gain must be ~0). Torch and
NumPy are seeded with --seed before every case, so both worlds of a pair get the same random draws (Fast3R was run
with seeds 0-4, the others with seed 0). TF32 is disabled.

Writes OUT/<model>-s<seed>-<stamp>.json (report) and OUT/<model>-s<seed>-<stamp>/<sequence>.npz (canonical geometry
of camera 1: points_camera, depth_camera_z). recon/score.py reads the reports.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import importlib.metadata
import json
import platform
import resource
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from systems.base import SYSTEMS, file_sha256, load_rgb_sequence, preprocess, load_network, predict, canonical_geometry  # noqa: E402

CONDITIONS = ['duplicate_reference', 'high_parallax']
WORLDS = ['a', 'b']
PER_VIEW = ('canonical/points_camera', 'canonical/depth_camera_z')


def array_digest(array):
    import numpy as np
    a = np.ascontiguousarray(array)
    return {'sha256': hashlib.sha256(a.tobytes()).hexdigest(), 'shape': list(a.shape), 'dtype': str(a.dtype)}


def retain(arrays):
    """Keep canonical/* arrays, with per-view geometry sliced to camera 1; record every dropped array by hash."""
    import numpy as np
    kept, dropped = {}, {}
    for key, value in arrays.items():
        if key.startswith('canonical/'):
            kept[key] = value if key not in PER_VIEW else np.asarray(value)[:1]
            if key in PER_VIEW:
                dropped[key + '[1:]'] = array_digest(np.asarray(value)[1:])
        else:
            dropped[key] = array_digest(value)
    return kept, {'policy': 'tiered', 'kept': 'canonical_reference_view', 'dropped': dropped}


def cases(dataset):
    groups = sorted({s['assembly_group'] for s in json.loads((dataset/'sequences.json').read_text())['sequences']})
    rows = []
    for group in groups:
        for condition in CONDITIONS:
            for world in WORLDS:
                sequence = load_rgb_sequence(dataset, f'{group}-{world}-{condition}')
                if sequence.assembly_group != group:
                    raise ValueError('Assembly metadata mismatch')
                rows.append({'assembly_group': group, 'world': world, 'condition': condition, 'sequence': sequence})
    return groups, rows


def save_report(path, report):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def version(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--model', choices=SYSTEMS, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', choices=['cpu', 'cuda:0'], default='cuda:0')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--out', type=Path, default=ROOT/'outputs/recon')
    args = parser.parse_args()
    import numpy as np
    import torch
    torch.set_num_threads(args.threads); torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable; no CPU fallback')
        torch.cuda.set_device(device)
    dataset = args.dataset.resolve()
    groups, rows = cases(dataset)
    lock_path = ROOT/'configs/models.lock.json'
    lock = json.loads(lock_path.read_text())
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out_dir = args.out.resolve(); out_dir.mkdir(parents=True, exist_ok=True)
    name = f'{args.model}-s{args.seed}-{stamp}'
    output = out_dir/name
    output.mkdir(exist_ok=False)
    report_path = out_dir/f'{name}.json'
    sources = [Path(__file__), lock_path, *sorted((ROOT/'recon/systems').glob('*.py'))]
    plan = {'device': args.device, 'precision': 'fp32', 'threads': args.threads, 'seed_per_sequence': args.seed,
            'worlds': WORLDS, 'conditions': CONDITIONS, 'assembly_groups': groups, 'models': [args.model]}
    report = {'schema_version': 1, 'created_at_utc': datetime.now(timezone.utc).isoformat(), 'model': args.model,
              'model_lock': lock['models'][args.model], 'plan': plan, 'status': 'running',
              'sequence_manifest_sha256': file_sha256(dataset/'sequences.json'),
              'dataset': str(dataset), 'device': args.device, 'precision': 'fp32',
              'python': platform.python_version(), 'ground_truth_inputs': [],
              'expected_case_count': len(rows), 'cases': [],
              'source_sha256': {str(p.resolve().relative_to(ROOT)): file_sha256(p) for p in sources},
              'versions': {p: version(p) for p in ['torch', 'torchvision', 'numpy', 'Pillow', 'safetensors', 'huggingface-hub',
                                                   'uniception', 'einops', 'timm', 'hydra-core', 'natsort']}}
    save_report(report_path, report)
    started = time.monotonic()
    try:
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        model = load_network(ROOT, lock, args.model, device)
        report['load_seconds'] = time.monotonic()-started
        report['parameter_count'] = sum(p.numel() for p in model.parameters())
        for case in rows:
            sequence = case['sequence']
            row = {k: v for k, v in case.items() if k != 'sequence'}
            row.update(sequence_id=sequence.sequence_id, status='failed', image_sha256=list(sequence.hashes),
                       images=[str(p.relative_to(dataset)) for p in sequence.paths], seed=args.seed)
            start = time.monotonic()
            try:
                np.random.seed(args.seed); torch.manual_seed(args.seed)
                upstream, tensors, row['preprocessing'] = preprocess(ROOT, lock, args.model, sequence)
                raw, wrapped = predict(model, args.model, upstream, tensors, device, 'fp32')
                row['inference_and_capture_seconds'] = time.monotonic()-start
                row['actual_tf32'] = {'matmul': torch.backends.cuda.matmul.allow_tf32,
                                      'cudnn': torch.backends.cudnn.allow_tf32}
                canonical = canonical_geometry(args.model, raw, wrapped, len(sequence.paths))
                arrays = {**raw, **wrapped, **{f'canonical/{key}': value for key, value in canonical.items()}}
                output_shapes = {key: list(value.shape) for key, value in arrays.items()}
                arrays, row['retention'] = retain(arrays)
                path = output/f'{sequence.sequence_id}.npz'
                np.savez_compressed(path, **arrays)
                row.update(status='ok', prediction_file=str(path.relative_to(out_dir)),
                           prediction_sha256=file_sha256(path),
                           reference_camera_points_sha256=hashlib.sha256(
                               np.ascontiguousarray(canonical['points_camera'][0]).tobytes()).hexdigest(),
                           output_shapes=output_shapes)
                del upstream, tensors, raw, wrapped, canonical, arrays
            except Exception as error:
                row.update(error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
            row['case_wall_seconds'] = time.monotonic()-start
            report['cases'].append(row)
            save_report(report_path, report)
            print(f'{args.model} {sequence.sequence_id}: {row["status"]} ({row["case_wall_seconds"]:.1f}s)', flush=True)
        report['status'] = 'completed' if all(r['status'] == 'ok' for r in report['cases']) else 'completed_with_failures'
    except Exception as error:
        report.update(status='failed', error=str(error), traceback=traceback.format_exc())
    finally:
        report['wall_seconds'] = time.monotonic()-started
        report['peak_process_rss_mib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
        report['source_changed_during_run'] = any(file_sha256(ROOT/p) != digest for p, digest in report['source_sha256'].items())
        if report['source_changed_during_run']:
            report.update(status='failed', error='Source changed during inference; reject this run')
        save_report(report_path, report)
        print(f'Saved {report_path}', flush=True)
    return 0 if report['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
