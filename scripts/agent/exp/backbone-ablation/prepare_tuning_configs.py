"""Write configs/ablation_backbone/tuning/SBM_<arm>.yaml for the tuning screen (run locally from the repository root).

Each config is its base arm's YAML (GRIT or GatedGCN+, job 75398) with only the keys in run_backbone.TUNING
changed, plus exp_name/exp_dir/test.test_model_dir. The script re-reads each file and checks that nothing
else differs from the base.
"""
import copy
from pathlib import Path
import sys

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE))


def flatten(value, prefix=''):
    if not isinstance(value, dict):
        return {prefix[:-1]: value}
    out = {}
    for key, item in value.items():
        out.update(flatten(item, f'{prefix}{key}.'))
    return out


def main():
    source = (HERE / 'run_backbone.py').read_text()
    namespace = {}
    start = source.index('TUNING = {')
    end = source.index('ARMS.update(')
    exec(source[start:end], namespace)
    tuning = namespace['TUNING']
    base_paths = {'grit': 'configs/ablation_backbone/SBM_higen_grit.yaml',
                  'gatedgcnplus': 'configs/ablation_backbone/SBM_higen_gatedgcnplus.yaml'}
    folder = ROOT / 'configs/ablation_backbone/tuning'
    folder.mkdir(exist_ok=True)
    for arm, (base, overrides) in tuning.items():
        base_raw = yaml.safe_load((ROOT / base_paths[base]).read_text())
        raw = copy.deepcopy(base_raw)
        for key, value in overrides.items():
            section, name = key.split('.')
            assert name in raw[section], (arm, key)
            raw[section][name] = value
        raw['exp_name'] = f'higen_{arm}'
        raw['exp_dir'] = f'exp/ablation_backbone/tuning/{arm}'
        raw['test']['test_model_dir'] = f'exp/ablation_backbone/tuning/{arm}/SBM/-'
        path = folder / f'SBM_{arm}.yaml'
        with open(path, 'w', newline='\n') as handle:
            yaml.safe_dump(raw, handle, sort_keys=False)
        a, b = flatten(yaml.safe_load(path.read_text())), flatten(base_raw)
        changed = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        assert set(changed) == set(overrides) | {'exp_name', 'exp_dir', 'test.test_model_dir'}, (arm, changed)
        print(arm, {k: (b[k], a[k]) for k in overrides})


if __name__ == '__main__':
    main()
