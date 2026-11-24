"""Prepare the two jobs interrupted by the 2026-11-22 disk-quota failure for resumption (run once on Piz).

Run from GDL-HiGen/exp. For each arm it moves the broken checkpoints (as found by check_outputs.py)
into results/quota-failure-20261122/<arm>/ (nothing is deleted), saves the old latest.json there, and
points latest.json at the last intact retained checkpoint. That is step 44,800 for all paper-split arms
(kept in lockstep) and step 67,200 for the no-mask control. Zero-byte *.tmp barrier files are moved too.
"""
import json
from pathlib import Path
import shutil

PLAN = {
    'backbone-ablation-papersplit-20261122': (['graphgps', 'grit', 'gatedgcnplus'], 44800,
                                              ['state_latest.pth', 'step_000048000.pth']),
    'backbone-ablation-nomask-20261122': (['graphgps_nomask'], 67200,
                                          ['state_latest.pth', 'step_000070400.pth', 'step_000073600.pth',
                                           'step_000076800.pth', 'step_000080000.pth', 'latest.tmp']),
}


def main():
    for job, (arms, step, broken) in PLAN.items():
        results = Path(job) / 'source' / 'results'
        quarantine = results / 'quota-failure-20261122'
        quarantine.mkdir(exist_ok=False)
        for tmp in sorted((results / 'matching').glob('*.tmp')):
            shutil.move(str(tmp), str(quarantine / tmp.name))
            print('moved', tmp, flush=True)
        for arm in arms:
            folder = results / arm
            old = json.loads((folder / 'latest.json').read_text())
            target = quarantine / arm
            target.mkdir()
            shutil.copy2(folder / 'latest.json', target / 'latest.json.before-reset')
            for name in broken:
                if (folder / name).exists():
                    shutil.move(str(folder / name), str(target / name))
                    print('moved', folder / name, flush=True)
            checkpoint = folder / f'step_{step:09d}.pth'
            assert checkpoint.is_file() and checkpoint.stat().st_size > 50_000_000, checkpoint
            new = {'checkpoint': str(checkpoint.resolve()), 'optimizer_step': step, 'run_id': old['run_id']}
            (folder / 'latest.json').write_text(json.dumps(new, indent=2) + '\n')
            print('RESET', job, arm, step, old['run_id'], flush=True)


if __name__ == '__main__':
    main()
