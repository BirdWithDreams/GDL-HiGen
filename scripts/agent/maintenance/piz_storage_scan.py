"""Read-only storage inventory of a project directory on Piz (used for the 2026-11-23 quota clean-up).

Usage: python3 piz_storage_scan.py PROJECT_ROOT OUTPUT_JSON
For every directory down to depth 4 under data/ and artifacts/ it records apparent size, file count,
newest modification date and the size of model checkpoints (*.pt, *.pth, *.ckpt, *.safetensors, *.bin).
It also counts how often each data/ and artifacts/runs/ folder name appears in the project's code,
configs and docs, so stale folders can be told apart from referenced ones. Nothing is modified.
"""
import json
import os
from pathlib import Path
import re
import sys
import time

CKPT = ('.pt', '.pth', '.ckpt', '.safetensors', '.bin')
TEXT = ('.py', '.yaml', '.yml', '.json', '.md', '.toml', '.sh', '.ipynb', '.txt', '.cfg')
TEXT_DIRS = ('src', 'scripts', 'configs', 'experiments', 'docs', 'tests', 'notebooks', '.agents')


def walk(root, max_depth):
    stats = {}
    root = Path(root)
    for directory, subdirs, files in os.walk(root):
        rel = Path(directory).relative_to(root.parent)
        depth = len(Path(directory).relative_to(root).parts)
        size = ckpt = 0
        newest = 0
        for name in files:
            try:
                st = os.lstat(os.path.join(directory, name))
            except OSError:
                continue
            size += st.st_size
            newest = max(newest, st.st_mtime)
            if name.endswith(CKPT):
                ckpt += st.st_size
        # attribute to every ancestor down to max_depth
        parts = rel.parts
        for k in range(1, min(len(parts), max_depth + 1) + 1):
            key = '/'.join(parts[:k])
            entry = stats.setdefault(key, {'bytes': 0, 'files': 0, 'ckpt_bytes': 0, 'newest': 0})
            entry['bytes'] += size
            entry['files'] += len(files)
            entry['ckpt_bytes'] += ckpt
            entry['newest'] = max(entry['newest'], newest)
    return stats


def references(project, names):
    counts = {n: 0 for n in names}
    files = {n: [] for n in names}
    patterns = {n: re.compile(r'(?<![\w.-])' + re.escape(n) + r'(?![\w.-])') for n in names}
    for top in TEXT_DIRS:
        base = project / top
        if not base.exists():
            continue
        for directory, _, fs in os.walk(base):
            if '.ipynb_checkpoints' in directory:
                continue
            for f in fs:
                if not f.endswith(TEXT):
                    continue
                path = os.path.join(directory, f)
                try:
                    if os.path.getsize(path) > 5_000_000:
                        continue
                    text = open(path, encoding='utf-8', errors='ignore').read()
                except OSError:
                    continue
                for n, p in patterns.items():
                    hits = len(p.findall(text))
                    if hits:
                        counts[n] += hits
                        if len(files[n]) < 5:
                            files[n].append(os.path.relpath(path, project))
    return counts, files


def main(project, output):
    project = Path(project)
    started = time.time()
    result = {'project': str(project), 'dirs': {}}
    for top, depth in (('data', 3), ('artifacts', 4)):
        result['dirs'].update(walk(project / top, depth))
    names = sorted({p.name for p in (project / 'data').iterdir() if p.is_dir()} |
                   {p.name for p in (project / 'artifacts' / 'runs').iterdir() if p.is_dir()} |
                   {p.name for p in (project / 'artifacts').iterdir() if p.is_dir()})
    result['reference_counts'], result['reference_files'] = references(project, names)
    result['seconds'] = time.time() - started
    Path(output).write_text(json.dumps(result))
    print('SCAN_DONE', len(result['dirs']), f"{result['seconds']:.0f}s", flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:3])
