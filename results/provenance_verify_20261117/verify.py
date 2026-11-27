import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

base = Path('/private/tmp/higen_provenance_verify_aQcy3V')
root = Path.cwd()
records = {}
for name in ('base', 'seed_changed', 'seed_changed_again', 'cache_changed'):
    directory = base / name / 'seed_1234/provenance'
    record = json.loads((directory / 'record.json').read_text())
    inventory = json.loads((directory / 'cache_inventory.json').read_text())
    actual_zip = subprocess.check_output(['shasum', '-a', '256', str(directory / 'source.zip')], text=True).split()[0]
    assert actual_zip == record['source_zip_sha256']
    with zipfile.ZipFile(directory / 'source.zip') as archive:
        assert set(archive.namelist()) == set(record['source_files'])
        for path, expected in record['source_files'].items():
            assert hashlib.sha256(archive.read(path)).hexdigest() == expected, path
            assert hashlib.sha256((root / path).read_bytes()).hexdigest() == expected, path
    cache = Path(record['cache_path'])
    cache_paths = {str(p.relative_to(cache)) for p in cache.rglob('*') if p.is_file() and not p.is_symlink()}
    assert cache_paths == set(inventory)
    for path, expected in inventory.items():
        assert hashlib.sha256((cache / path).read_bytes()).hexdigest() == expected, path
    canonical = json.dumps(inventory, sort_keys=True, separators=(',', ':')).encode()
    assert hashlib.sha256(canonical).hexdigest() == record['cache_inventory_sha256']
    for filename, key in [('input_config.yaml', 'input_config_sha256'), ('split_manifest.json', 'split_manifest_sha256')]:
        assert hashlib.sha256((directory / filename).read_bytes()).hexdigest() == record[key]
    assert (directory / 'git-head.txt').read_text().strip() == subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    records[name] = record
    print(name, 'source_files', len(record['source_files']), 'cache_files', len(inventory),
          'source_zip_sha256', actual_zip, 'cache_sha256', record['cache_inventory_sha256'],
          'permutation_seed', record['seed_roles']['permutation'])
assert records['base']['cache_inventory_sha256'] == records['seed_changed']['cache_inventory_sha256']
assert records['seed_changed']['cache_inventory_sha256'] == records['seed_changed_again']['cache_inventory_sha256']
assert records['seed_changed']['seed_roles']['permutation'] == 5678
assert records['seed_changed_again']['seed_roles']['permutation'] == 5679
assert records['base']['cache_inventory_sha256'] != records['cache_changed']['cache_inventory_sha256']
assert records['base']['split_manifest_sha256'] == records['cache_changed']['split_manifest_sha256']
print('Source, all cache entries, configs, manifests and HEAD verified for all records.')
print('Permutation-seed distinction is declared metadata; cache generation was not verified.')
