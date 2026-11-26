"""Build report tables/figure copies from saved results only. No experiment calls."""
import csv,hashlib,json,shutil,statistics
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
T=HERE/'tables';T.mkdir(exist_ok=True)
F=HERE/'figures';F.mkdir(exist_ok=True)

def read(p):return json.loads((ROOT/p).read_text())
def csvrows(p):return list(csv.DictReader((ROOT/p).open()))
def pm(d,k):
 x=d[k];return f"{x['mean']:.5f} $\\pm$ {x['sample_sd']:.5f}"
def table(name,header,rows,caption,label,small=True):
 cols='l'+'r'*(len(header)-1)
 lines=['\\begin{table}[htbp]','\\centering'+('\\footnotesize' if small else ''),
 '\\setlength{\\tabcolsep}{4pt}', '\\begin{tabular}{'+cols+'}\\toprule',
 ' & '.join(header)+r'\\\midrule']
 lines += [' & '.join(map(str,row))+r'\\' for row in rows]
 lines += ['\\bottomrule\\end{tabular}', '\\caption{'+caption+'}\\label{'+label+'}','\\end{table}']
 (T/name).write_text('\n'.join(lines)+'\n')
ws=read('reports/ws-multiseed-2026-11-13/aggregate.json')
ba=read('reports/ba-multiseed-2026-11-13/aggregate.json');im=read('reports/imdb-binary/aggregate.json')
datasets=[('WS $p=0$',ws['p000']),('WS $p=0.1$',ws['p010']),('WS $p=1$',ws['p100']),('BA',ba),('IMDB',im)]
table('dataset-main.tex',['Dataset','Degree $\\mmd$','Clustering $\\mmd$','Generated $n$','Mean degree'],
 [[name,pm(d,'degree_mmd2'),pm(d,'clustering_mmd2'),pm(d,'nodes_mean'),pm(d,'mean_degree')] for name,d in datasets],
 'Main structural comparison: mean $\\pm$ sample SD across three runs. Each run uses 24 test references and 60 outputs. All 540 WS and 180 BA HGs are valid; IMDB has 178/180 valid HGs.','tab:families')
h=read('reports/hierarchy-analysis/metrics.json')
table('hierarchy.tex',['Condition','$K$','Mean/max size','$Q$','Internal share','Pilot ARI'],
 [[name.replace('p=',' $p=' )+'$' if name.startswith('WS') else name,
 f"{d['communities']:.2f}",f"{d['mean_size']:.2f}/{d['max_size']:.2f}",f"{d['modularity']:.3f}",f"{d['within_fraction']:.3f}",f"{statistics.mean(x['ari_seed_pair'] for x in d['stability']):.3f}"] for name,d in h.items()],
 'Training SC0 statistics average 84 graphs per condition. Pilot ARI uses only three selected graphs and two alternative seeds; it is not a population estimate.','tab:hierarchy')
tri=read('reports/imdb-hierarchy-mechanism/summary.json')
tr=[]
for subset,title in [('all','All 84'),('nonisomorphic','Changed 14'),('coarse_isomorphic','Other 70')]:
 for v,offset in [('base',2718),('alt',7001)]:
  d=tri['source'][subset][v];get=lambda k:d[k]['mean']
  tr.append([title,str(offset),f"{get('internal_edges'):.2f}/{get('external_edges'):.2f}",f"{get('triangles_total'):.2f}",f"{get('triangles_within'):.2f}",f"{get('triangles_two_communities'):.2f}",f"{get('triangles_three_communities'):.2f}"])
table('triangles.tex',['Subset','Offset','In/out edges','All tri.','Within','Two comm.','Three comm.'],tr,
 'Mean source edge and triangle allocations. Total triangles are invariant for every paired source, not only in aggregate.','tab:triangles')
swap=read('reports/imdb-hierarchy-swap/results.json')
table('swap-main.tex',['Variant','Degree $\\mmd$','Clustering $\\mmd$','Mean clustering'],
 [[v,pm(d,'degree_mmd2'),pm(d,'clustering_mmd2'),pm(d,'mean_clustering')] for v,d in swap['aggregate'].items()],
 'Four-condition IMDB results, mean $\\pm$ sample SD across three matched training seeds.','tab:swap')
by={(x['variant'],x['training_seed']):x for x in swap['per_seed']}
table('swap-diagnostics.tex',['Variant','Nodes','Density','Triangles/graph','Mean degree'],
 [[v,pm(d,'mean_nodes'),pm(d,'mean_density'),pm(d,'mean_triangles'),pm(d,'mean_degree')] for v,d in swap['aggregate'].items()],
 'Additional generated graph diagnostics across three training seeds. Raw triangle counts depend on size and degree.','tab:swapdiagnostics')
table('swap-seeds.tex',['Seed','A','B','C','D','C$-$B'],
 [[s]+[f"{by[v,s]['clustering_mmd2']:.5f}" for v in 'ABCD']+[f"{by['C',s]['clustering_mmd2']-by['B',s]['clustering_mmd2']:+.5f}"] for s in (51101,52202,53303)],
 'Per-seed clustering MMD$^2$. C approximates B in mean but not uniformly by seed.','tab:swapseeds')
allrows=[]
for r in csvrows('reports/ws-multiseed-2026-11-13/per-seed.csv'):
 allrows.append([f"WS {r['p']}",r['training_seed'],r['sampling_seed']]+[f"{float(r[k]):.5f}" for k in ('degree_mmd2','clustering_mmd2')]+[f"{float(r['nodes_mean']):.2f}",f"{float(r['mean_clustering']):.3f}"])
for label,p in [('BA','reports/ba-multiseed-2026-11-13/per-seed.csv'),('IMDB A','reports/imdb-binary/per-seed.csv')]:
 for r in csvrows(p):allrows.append([label,r['training_seed'],r['sampling_seed']]+[f"{float(r[k]):.5f}" for k in ('degree_mmd2','clustering_mmd2')]+[f"{float(r['nodes_mean']):.2f}",f"{float(r['mean_clustering']):.3f}"])
table('all-seeds.tex',['Condition','Train seed','Sample seed','Degree $\\mmd$','Clust. $\\mmd$','$n$','$\\bar c$'],allrows,
 'Individual main-family results, exported directly from archived per-seed CSVs. No new evaluation or graph generation is performed.','tab:allseeds')
deltas=[]
for seed in (51101,52202,53303):
 for v in 'BCD':
  a=by['A',seed];b=by[v,seed]
  deltas.append([str(seed),v]+[f"{b[k]-a[k]:+.5f}" for k in ('clustering_mmd2','degree_mmd2','mean_clustering','mean_nodes','mean_density')])
table('swap-deltas.tex',['Seed','Var.','$\\Delta$ clust. $\\mmd$','$\\Delta$ degree $\\mmd$','$\\Delta\\bar c$','$\\Delta n$','$\\Delta$ density'],deltas,
 'Paired changes relative to A. Signs refer to the metric itself: larger MMD$^2$ is worse; local clustering, size and density changes are descriptive.','tab:deltas')
ints=[]
for j,seed in enumerate((51101,52202,53303)):
 ints.append([str(seed)]+[f"{swap['interaction'][k]['per_seed'][j]:+.5f}" for k in ('clustering_mmd2','degree_mmd2','mean_clustering','mean_nodes','mean_density')])
table('interaction.tex',['Seed','Clust. $\\mmd$','Degree $\\mmd$','Mean clustering','Nodes','Density'],ints,
 'Interaction contrasts $B-C-D+A$, calculated separately within each matched seed.','tab:interaction')
source_paths=[('WS $p=0$','data/ws/ws120_n30_k4_p000/e60ed6fa4d05819b/manifest.json'),('WS $p=0.1$','data/ws/ws120_n30_k4_p010/7ce784da8f42f988/manifest.json'),('WS $p=1$','data/ws/ws120_n30_k4_p100/ee84fa57670cc469/manifest.json'),('BA','data/ba/ba120_n30_m2/3124433ea041b3e0/manifest.json'),('IMDB','data/imdb/cache/imdb_binary120/156e72e4b6362d89/manifest.json')]
source_rows=[]
for label,path in source_paths:
 graphs=read(path)['graphs'];avg=lambda k:statistics.mean(g[k] for g in graphs)
 source_rows.append([label,str(len(graphs)),f"{min(g['nodes'] for g in graphs)}--{max(g['nodes'] for g in graphs)}",f"{avg('nodes'):.3f}",f"{avg('edges'):.3f}",f"{avg('average_clustering'):.3f}"])
table('source-stats.tex',['Condition','Graphs','Node range','Mean nodes','Mean edges','Mean clustering'],source_rows,
 'Source-cohort properties from archived manifests, before splitting. These differ from training-only hierarchy statistics and held-out reference statistics.','tab:sourcestats')
seedrows=[['WS $p=0$','141000','1101, 2202, 3303','501101, 502202, 503303'],['WS $p=0.1$','142000','11101, 12202, 13303','511101, 512202, 513303'],['WS $p=1$','143000','21101, 22202, 23303','521101, 522202, 523303'],['BA','241000','41101, 42202, 43303','541101, 542202, 543303'],['IMDB','341000 (selection)','51101, 52202, 53303','551101, 552202, 553303']]
table('seeds.tex',['Condition','Source base','Training seeds','Sampling seeds'],seedrows,
 'Fixed source and run seeds. Source base plus sample index generates synthetic cohorts; IMDB uses a catalog selection permutation.','tab:seeds')
figures={'family-comparison.png':'reports/imdb-binary/comparison.png','triangle-placement.png':'reports/imdb-hierarchy-mechanism/paired-source-changes.png','swap-paired.png':'reports/imdb-hierarchy-swap/paired-quality.png'}
for name,p in figures.items():shutil.copyfile(ROOT/p,F/name)
# Hash only archived source artifacts and implementation/configuration text, never modify them.
paths=[ROOT/'EXPERIMENT_LOG.md',ROOT/'README.md']
for directory in ['reports/macos-smoke-2026-11-13','reports/ws-integration-2026-11-13','reports/ws-preliminary-2026-11-13','reports/ws-multiseed-2026-11-13','reports/ba-multiseed-2026-11-13','reports/imdb-binary','reports/hierarchy-analysis','reports/hierarchy-sensitivity','reports/imdb-hierarchy-sensitivity','reports/imdb-hierarchy-mechanism','reports/imdb-hierarchy-swap','reports/imdb-tensor-audit']:
 paths += [p for p in (ROOT/directory).iterdir() if p.suffix in ('.json','.csv') or p.name=='REPORT.md']
paths += [ROOT/path for _,path in source_paths]
paths += list((ROOT/'configs').rglob('*.yaml'))+list((ROOT/'scripts').glob('*.py'))
paths += [ROOT/p for p in ['utils/dataset/graph_corsening.py','utils/higen_data.py','utils/structural_metrics.py','model_higen.py','higen_runner.py']]
manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(paths)) if p.is_file()}
(HERE/'source-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('Built tables, copied figures and fingerprinted',len(manifest),'source artifacts')
