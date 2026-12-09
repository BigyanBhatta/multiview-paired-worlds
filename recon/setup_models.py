"""Fetch the pinned model sources, checkpoints and extra packages of configs/models.lock.json.

Usage: python recon/setup_models.py [--models vggt pi3 ...]

Per model: clone source_url into source_dir at source_revision (MapAnything also needs the DINOv2 source); download
config.json and the weights at checkpoint_revision into checkpoint_dir and check length and SHA-256 against the lock;
pip install extra_packages with --no-deps into extra_site_dir. Inference itself never downloads anything.
VGGT-Omega is gated: request access on its Hugging Face page and log in (hf auth login) before fetching it.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
LOCK = json.loads((ROOT/'configs/models.lock.json').read_text())


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def checkout(url, relative, revision):
    path = ROOT/relative
    if not (path/'.git').exists():
        subprocess.run(['git', 'clone', '--quiet', url, str(path)], check=True)
    if subprocess.run(['git', '-C', str(path), 'cat-file', '-e', f'{revision}^{{commit}}'], capture_output=True).returncode:
        subprocess.run(['git', '-C', str(path), 'fetch', '--quiet', 'origin', revision], check=True)
    subprocess.run(['git', '-C', str(path), 'checkout', '--quiet', '--detach', revision], check=True)
    head = subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()
    if head != revision:
        raise RuntimeError(f'{relative} is at {head}, not {revision}')
    print(f'{relative} @ {revision[:12]}', flush=True)


def fetch(entry, filename, expected_sha, expected_size=None):
    from huggingface_hub import hf_hub_download
    directory = ROOT/entry['checkpoint_dir']
    path = directory/filename
    if not path.exists() or sha256(path) != expected_sha:
        print(f'fetching {entry["repo_id"]}/{filename} @ {entry["checkpoint_revision"][:12]}', flush=True)
        path = Path(hf_hub_download(entry['repo_id'], filename, revision=entry['checkpoint_revision'],
                                    local_dir=str(directory)))
    if sha256(path) != expected_sha or (expected_size is not None and path.stat().st_size != expected_size):
        raise RuntimeError(f'{path} does not match the lock; do not use it')
    print(f'{path.relative_to(ROOT)} ok', flush=True)


def extra_packages(entry):
    if 'extra_site_dir' not in entry:
        return
    site = ROOT/entry['extra_site_dir']
    pins = [f'{name}=={spec["version"]}' for name, spec in entry['extra_packages'].items()]
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', '--no-deps', '--upgrade', '--target', str(site), *pins], check=True)
    print(f'{entry["extra_site_dir"]}: {" ".join(pins)}', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--models', nargs='+', choices=list(LOCK['models']), default=list(LOCK['models']))
    a = ap.parse_args()
    os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
    for name in a.models:
        entry = LOCK['models'][name]
        checkout(entry['source_url'], entry['source_dir'], entry['source_revision'])
        if 'encoder_source_url' in entry:
            checkout(entry['encoder_source_url'], entry['encoder_source_dir'], entry['encoder_source_revision'])
        if entry['config_sha256'] is not None:
            fetch(entry, 'config.json', entry['config_sha256'])
        fetch(entry, entry['weights_file'], entry['weights_sha256'], entry['weights_size_bytes'])
        extra_packages(entry)


if __name__ == '__main__':
    main()
