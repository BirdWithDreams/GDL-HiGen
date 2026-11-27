from pathlib import Path
import yaml
root = Path('/private/tmp/higen_provenance_verify_aQcy3V')
config = yaml.safe_load(Path('configs/higen_Enz_paper.yaml').read_text())
config['dataset']['data_path'] = str(root) + '/'
(root / 'changed-cache.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
target = sorted((root / 'enzyme/model_higen_train_BFSDC_precompute').glob('*.p'))[0]
with target.open('ab') as f:
    f.write(b'\nprovenance-test-mutation\n')
print('Changed copied cache file:', target.name)
