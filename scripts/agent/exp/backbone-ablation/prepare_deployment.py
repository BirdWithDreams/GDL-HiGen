"""Write the deployment file list and SHA-256 manifest for the backbone ablation.

Run locally from the repository root. Outputs (in this directory):
  deployment_files.txt      relative paths for .agents/skills/piz-slurm/scripts/sync.sh (manifest included)
  deployment_manifest.json  hashes that launch_all.py verifies inside the allocation
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
STAGE = Path(__file__).resolve().parent.relative_to(ROOT)
CODE = ['higen_runner.py', 'model_higen.py']
CONFIGS = ['configs/paper_candidate_SBM_higen.yaml',
           'configs/ablation_backbone/SBM_higen_grit.yaml',
           'configs/ablation_backbone/SBM_higen_gatedgcnplus.yaml',
           'configs/ablation_backbone/SBM_higen_graphgps_nomask.yaml',
           'configs/ablation_backbone/SBM_higen_m.yaml'] + sorted(
    f'configs/ablation_backbone/tuning/{p.name}' for p in (Path(__file__).resolve().parents[4] / 'configs/ablation_backbone/tuning').glob('*.yaml'))
STAGE_FILES = ['run_backbone.py', 'launch_all.py', 'launch.sbatch', 'launch_paper_split.sbatch', 'prepare_paper_split.py', 'launch_nomask.sbatch', 'launch_higen_m.sbatch',
               'analysis/generate_local.py', 'analysis/seed_stability.py',
               'launch_tuning.sbatch', 'prepare_tuning_configs.py']


def main():
    files = list(CODE) + list(CONFIGS)
    files += sorted(str(p.relative_to(ROOT)).replace('\\', '/') for p in (ROOT / 'utils').rglob('*.py')
                    if '__pycache__' not in p.parts)
    files += [f'{STAGE.as_posix()}/{name}' for name in STAGE_FILES]
    for name in files:
        assert (ROOT / name).is_file(), name
    manifest = {'files': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in files}}
    manifest_path = ROOT / STAGE / 'deployment_manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    files.append(f'{STAGE.as_posix()}/deployment_manifest.json')
    # LF only: the sync helper rejects carriage returns.
    with open(ROOT / STAGE / 'deployment_files.txt', 'w', newline='\n') as handle:
        handle.write('\n'.join(files) + '\n')
    print(f'PREPARED {len(manifest["files"])} hashed files, {len(files)} to transfer')


if __name__ == '__main__':
    main()
