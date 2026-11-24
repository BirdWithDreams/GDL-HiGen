"""List (default) or delete redundant intermediate checkpoints under GDL-HiGen/exp on piz.

A file is a candidate only if it is named step_<digits>.pth. It is KEPT when any of these hold:
  - its step has an evaluation: <run>/evaluations/step_N*/ exists, or <run>/validation_<N>.json exists;
  - it is the largest step in its directory (final);
  - it is the target of <run>/latest.json, or its step equals the step in <run>/complete.json;
  - its path or <dir>/<name> is mentioned in any small text file under exp/ (json/md/txt/py/yaml/jsonl
    < 5 MB, outside wandb/ and evaluations/), e.g. prepared.json, selection.json, diagnostics records;
  - its run directory is under an excluded experiment (see EXCLUDE).
All other files (state_latest.pth, resume_latest.pth, initial.pth, starts/, before-one-gpu/...) are never touched.

  python3 prune_checkpoints.py list   <manifest.json>   # read-only; writes manifest + summary
  python3 prune_checkpoints.py delete <manifest.json>   # deletes exactly the manifest's files,
                                                        # skipping any whose size/mtime changed
"""
import json, os, re, sys
from collections import defaultdict
from pathlib import Path

EXP = Path.home()/'projects/GDL-HiGen/exp'
EXCLUDE = ('defence-baselines-20261115', 'defence-sequential-20261116', 'fidelity-flags-20261116')
STEP = re.compile(r'^step_(\d+)\.pth$')
REF = re.compile(r'[\w./-]*step_\d+\.pth')
TEXT = ('.json', '.md', '.txt', '.py', '.yaml', '.yml', '.jsonl', '.log', '.out')


def referenced_paths():
    refs = set()
    for dirpath, dirnames, files in os.walk(EXP):
        dirnames[:] = [d for d in dirnames if d not in ('wandb', 'evaluations', '__pycache__')]
        for f in files:
            p = Path(dirpath)/f
            if not f.endswith(TEXT):
                continue
            try:
                if p.stat().st_size > 5*2**20:
                    continue
                text = p.read_text(errors='ignore')
            except OSError:
                continue
            for m in REF.findall(text):
                refs.add(m)
    return refs


def evaluated_steps(run):
    steps = set()
    ev = run/'evaluations'
    if ev.is_dir():
        for d in ev.iterdir():
            m = re.match(r'step_(\d+)', d.name)
            if m:
                steps.add(int(m.group(1)))
    for f in run.glob('validation_*.json'):
        m = re.match(r'validation_(\d+)\.json', f.name)
        if m:
            steps.add(int(m.group(1)))
    return steps


def plan():
    refs = referenced_paths()
    ref_names = {r.split('/')[-1] for r in refs}
    ref_tails = {'/'.join(r.split('/')[-2:]) for r in refs}
    ref_full = {r for r in refs if r.startswith('/')}
    keep, delete = [], []
    dirs = defaultdict(list)
    for dirpath, dirnames, files in os.walk(EXP):
        dirnames[:] = [d for d in dirnames if d not in ('wandb', 'evaluations', '__pycache__')]
        for f in files:
            m = STEP.match(f)
            if m:
                dirs[Path(dirpath)].append((int(m.group(1)), f))
    for run, items in sorted(dirs.items()):
        rel = run.relative_to(EXP)
        excluded = rel.parts[0] in EXCLUDE
        evaluated = evaluated_steps(run)
        final = max(s for s, _ in items)
        pinned = set()
        try:
            pinned.add(Path(json.loads((run/'latest.json').read_text())['checkpoint']).name)
        except Exception:
            pass
        try:
            done = json.loads((run/'complete.json').read_text())
            pinned.add(f'step_{int(done["step"]):09d}.pth')
        except Exception:
            pass
        for step, name in sorted(items):
            p = run/name
            st = p.stat()
            tail = f'{run.name}/{name}'
            reasons = []
            if excluded: reasons.append('excluded experiment')
            if step in evaluated: reasons.append('evaluated')
            if step == final: reasons.append('final')
            if name in pinned: reasons.append('latest/complete')
            if str(p) in ref_full or tail in ref_tails: reasons.append('referenced')
            elif name in ref_names and not reasons:
                # bare file name mentioned somewhere: keep to be safe
                reasons.append('name referenced')
            row = {'path': str(p), 'size': st.st_size, 'mtime': st.st_mtime, 'step': step,
                   'run': str(rel), 'reasons': reasons}
            (keep if reasons else delete).append(row)
    return keep, delete


def summarize(keep, delete):
    by = defaultdict(lambda: [0, 0, 0, 0, []])
    for r in keep:
        b = by[r['run']]; b[0] += 1; b[1] += r['size']
    for r in delete:
        b = by[r['run']]; b[2] += 1; b[3] += r['size']; b[4].append(r['step'])
    lines = [f'{"run":70s} {"keep":>5s} {"keepMB":>8s} {"del":>5s} {"delMB":>8s}  deleted steps']
    for run, (nk, sk, nd, sd, steps) in sorted(by.items(), key=lambda x: -x[1][3]):
        st = sorted(steps)
        span = f'{st[0]}..{st[-1]}' if st else '-'
        lines.append(f'{run:70s} {nk:5d} {sk/2**20:8.0f} {nd:5d} {sd/2**20:8.0f}  {span}')
    lines.append(f'TOTAL keep {len(keep)} files {sum(r["size"] for r in keep)/2**30:.2f} GiB; '
                 f'delete {len(delete)} files {sum(r["size"] for r in delete)/2**30:.2f} GiB')
    return '\n'.join(lines)


def main():
    action, manifest = sys.argv[1], Path(sys.argv[2])
    if action == 'list':
        keep, delete = plan()
        manifest.write_text(json.dumps({'keep': keep, 'delete': delete}, indent=1))
        manifest.with_suffix('.txt').write_text(summarize(keep, delete) + '\nDONE\n')
    elif action == 'delete':
        data = json.loads(manifest.read_text())
        freed, skipped, removed = 0, [], 0
        for r in data['delete']:
            p = Path(r['path'])
            try:
                st = p.stat()
            except FileNotFoundError:
                skipped.append((r['path'], 'missing')); continue
            if st.st_size != r['size'] or st.st_mtime != r['mtime'] or not STEP.match(p.name) \
                    or Path(r['path']).relative_to(EXP).parts[0] in EXCLUDE:
                skipped.append((r['path'], 'changed or not eligible')); continue
            p.unlink(); freed += st.st_size; removed += 1
        log = {'removed': removed, 'freed_GiB': freed/2**30, 'skipped': skipped}
        manifest.with_name(manifest.stem + '-deleted.json').write_text(json.dumps(log, indent=1))
        print(json.dumps({k: v for k, v in log.items() if k != 'skipped'}), 'skipped', len(skipped))
    else:
        raise SystemExit('action must be list or delete')


if __name__ == '__main__':
    main()
