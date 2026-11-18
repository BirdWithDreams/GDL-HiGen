"""Copy small author-cached graph subsets for isolated pipeline checks."""
from pathlib import Path
import shutil

for dataset, order in [('enzyme', 'BFSDC'), ('SBM', 'DFS')]:
    for split, count in [('train', 4), ('dev', 2), ('test', 2)]:
        folder = f'model_higen_{split}_{order}_precompute'
        source = Path('data') / dataset / folder
        files = sorted(source.glob('*.p'))[:count]
        if len(files) != count:
            raise FileNotFoundError(f'Expected at least {count} cached graphs in {source}')
        target = Path('data/repro_smoke') / dataset / folder
        target.mkdir(parents=True, exist_ok=True)
        for file in files:
            dest = target / file.name
            if not dest.exists():
                shutil.copy2(file, dest)
