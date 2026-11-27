"""Create immutable, scoped provenance records for local training runs."""
import hashlib
import importlib.metadata
import json
import os
import platform
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIRS = ('utils', 'scripts', 'configs')
SOURCE_SUFFIXES = {'.py', '.yaml', '.yml', '.cpp', '.h'}
ROOT_FILES = ('main.py', 'model_higen.py', 'higen_runner.py', 'pyproject.toml',
              'requirement.txt', 'requirements-macos.txt', 'uv.lock')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def source_files():
    paths = [ROOT / name for name in ROOT_FILES if (ROOT / name).is_file()]
    orca = ROOT / 'utils' / 'orca' / 'orca'
    if orca.is_file() and not orca.is_symlink():
        paths.append(orca)
    for name in SOURCE_DIRS:
        for path in (ROOT / name).rglob('*'):
            if (path.is_file() and not path.is_symlink() and path.suffix in SOURCE_SUFFIXES
                    and not any(part.startswith('.') or part == '__pycache__' for part in path.relative_to(ROOT).parts)):
                paths.append(path)
    return sorted(paths)


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True)


def snapshot(output, config_path, cache, command, seed_roles, gpu):
    """Snapshot inputs before execution; existing destination is always rejected."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    cache = Path(cache).resolve()
    manifest = cache / 'split_manifest.json'
    if not manifest.is_file():
        raise ValueError(f'Missing split manifest: {manifest}')
    shutil.copyfile(config_path, output / 'input_config.yaml')
    shutil.copyfile(manifest, output / 'split_manifest.json')
    source = source_files()
    with zipfile.ZipFile(output / 'source.zip', 'x', zipfile.ZIP_DEFLATED) as archive:
        for path in source:
            archive.write(path, str(path.relative_to(ROOT)))
    cache_files = sorted(p for p in cache.rglob('*') if p.is_file() and not p.is_symlink())
    cache_inventory = {str(p.relative_to(cache)): sha256(p) for p in cache_files}
    if not any(name.endswith('.p') for name in cache_inventory):
        raise ValueError('Cache contains no .p files')
    inventory_bytes = json.dumps(cache_inventory, sort_keys=True, separators=(',', ':')).encode()
    packages = sorted(f'{d.metadata.get("Name", "unknown")}=={d.version}' for d in importlib.metadata.distributions())
    (output / 'packages.txt').write_text('\n'.join(packages) + '\n')
    (output / 'git-head.txt').write_text(git('rev-parse', 'HEAD'))
    (output / 'git-status.txt').write_text(git('status', '--short', '--untracked-files=all'))
    (output / 'cache_inventory.json').write_text(json.dumps(cache_inventory, indent=2, sort_keys=True) + '\n')
    identity = {'source_zip_sha256': sha256(output / 'source.zip'),
                'source_files': {str(p.relative_to(ROOT)): sha256(p) for p in source},
                'input_config_sha256': sha256(output / 'input_config.yaml'),
                'split_manifest_sha256': sha256(output / 'split_manifest.json'),
                'cache_inventory_sha256': hashlib.sha256(inventory_bytes).hexdigest(),
                'cache_path': str(cache), 'seed_roles': seed_roles, 'command': command,
                'working_directory': str(ROOT), 'gpu_argument': gpu,
                'platform': platform.platform(), 'machine': platform.machine(),
                'python': sys.version, 'python_executable': sys.executable,
                'note': 'Input snapshot before execution. Actual device, loader order, effective configuration and checkpoints are recorded separately after execution; files must remain unchanged during a run.'}
    (output / 'record.json').write_text(json.dumps(identity, indent=2, sort_keys=True) + '\n')
    return identity


def finish(output, model_dir, loader_order, returncode, runtime_config=None):
    """Record actual runner artifacts without modifying the input snapshot."""
    output = Path(output)
    model_dir = Path(model_dir)
    checkpoint_files = sorted(model_dir.glob('model_snapshot_*.pth')) if model_dir.exists() else []
    configs = sorted(model_dir.glob('config_*.yaml')) if model_dir.exists() else []
    artifacts = output / 'post_run'
    artifacts.mkdir(exist_ok=False)
    for config in configs:
        shutil.copyfile(config, artifacts / config.name)
    if Path(loader_order).is_file():
        shutil.copyfile(loader_order, artifacts / 'loaded_graph_order.json')
    if runtime_config is not None and Path(runtime_config).is_file():
        shutil.copyfile(runtime_config, artifacts / 'runtime_config.yaml')
    record = {'returncode': returncode,
              'checkpoint_sha256': {str(p.resolve()): sha256(p) for p in checkpoint_files},
              'effective_config_sha256': {p.name: sha256(p) for p in artifacts.glob('config_*.yaml')},
              'runtime_config_sha256': sha256(artifacts / 'runtime_config.yaml') if (artifacts / 'runtime_config.yaml').exists() else None,
              'loader_order_sha256': sha256(artifacts / 'loaded_graph_order.json') if (artifacts / 'loaded_graph_order.json').exists() else None,
              'note': 'Runtime config includes main.py overrides but precedes runner-derived dataset statistics; see source and training log. A missing artifact indicates an incomplete or failed run.'}
    (artifacts / 'record.json').write_text(json.dumps(record, indent=2, sort_keys=True) + '\n')
