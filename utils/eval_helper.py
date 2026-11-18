###############################################################################
#
# Some code is adapted from https://github.com/JiaxuanYou/graph-generation
#
###############################################################################
import os
import copy
import numpy as np
import networkx as nx
import subprocess as sp
import tempfile
import concurrent.futures
from random import shuffle
from datetime import datetime
from scipy.linalg import eigvalsh
from utils.dist_helper import compute_mmd, gaussian_emd, gaussian, emd, gaussian_tv

PRINT_TIME = False
__all__ = [
    'clean_graphs', 'degree_stats', 'clustering_stats', 'orbit_stats_all', 'spectral_stats',
    'eval_acc_lobster_graph'
]


def find_nearest_idx(array, value):
  idx = (np.abs(array - value)).argmin()
  return idx


def clean_graphs(graph_real, graph_pred, npr=None):
  ''' Selecting graphs generated that have the similar sizes.
    It is usually necessary for GraphRNN-S version, but not the full GraphRNN model.
    '''

  if npr is None:
    shuffle(graph_real)
    shuffle(graph_pred)
  else:
    npr.shuffle(graph_real)
    npr.shuffle(graph_pred)

  # get length
  real_graph_len = np.array(
      [len(graph_real[i]) for i in range(len(graph_real))])
  pred_graph_len = np.array(
      [len(graph_pred[i]) for i in range(len(graph_pred))])

  # select pred samples
  # The number of nodes are sampled from the similar distribution as the training set
  pred_graph_new = []
  pred_graph_len_new = []
  for value in real_graph_len:
    pred_idx = find_nearest_idx(pred_graph_len, value)
    pred_graph_new.append(graph_pred[pred_idx])
    pred_graph_len_new.append(pred_graph_len[pred_idx])

  return graph_real, pred_graph_new


def degree_worker(G):
  return np.array(nx.degree_histogram(G))


def degree_stats(graph_ref_list, graph_pred_list, is_parallel=True, kernel = "gaussian_tv"):
  ''' Compute the distance between the degree distributions of two unordered sets of graphs.
    Args:
      graph_ref_list, graph_target_list: two lists of networkx graphs to be evaluated
    '''
  sample_ref = []
  sample_pred = []
  # in case an empty graph is generated
  graph_pred_list_remove_empty = [
      G for G in graph_pred_list if not G.number_of_nodes() == 0
  ]
  
  prev = datetime.now()
  if is_parallel:
    with concurrent.futures.ThreadPoolExecutor() as executor:
      for deg_hist in executor.map(degree_worker, graph_ref_list):
        sample_ref.append(deg_hist)
    with concurrent.futures.ThreadPoolExecutor() as executor:
      for deg_hist in executor.map(degree_worker, graph_pred_list_remove_empty):
        sample_pred.append(deg_hist)

  else:
    for i in range(len(graph_ref_list)):
      degree_temp = np.array(nx.degree_histogram(graph_ref_list[i]))
      sample_ref.append(degree_temp)
    for i in range(len(graph_pred_list_remove_empty)):
      degree_temp = np.array(
          nx.degree_histogram(graph_pred_list_remove_empty[i]))
      sample_pred.append(degree_temp)
  # print(len(sample_ref), len(sample_pred))

  if not kernel == "gaussian_tv":
    print("using gaussian_emd Kernel to compute degree MMD")
    mmd_dist = compute_mmd(sample_ref, sample_pred, kernel=gaussian_emd)
  else:
    mmd_dist = compute_mmd(sample_ref, sample_pred, kernel=gaussian_tv)

  elapsed = datetime.now() - prev
  if PRINT_TIME:
    print('Time computing degree mmd: ', elapsed)
  return mmd_dist

###############################################################################

def spectral_worker(G):
  # eigs = nx.laplacian_spectrum(G)
  eigs = eigvalsh(nx.normalized_laplacian_matrix(G).todense())  
  spectral_pmf, _ = np.histogram(eigs, bins=200, range=(-1e-5, 2), density=False)
  spectral_pmf = spectral_pmf / spectral_pmf.sum()

  return spectral_pmf

def spectral_stats(graph_ref_list, graph_pred_list, is_parallel=True, kernel = "gaussian_tv"):
  ''' Compute the distance between the degree distributions of two unordered sets of graphs.
    Args:
      graph_ref_list, graph_target_list: two lists of networkx graphs to be evaluated
    '''
  sample_ref = []
  sample_pred = []
  # in case an empty graph is generated
  graph_pred_list_remove_empty = [
      G for G in graph_pred_list if not G.number_of_nodes() == 0
  ]

  prev = datetime.now()
  if is_parallel:
    with concurrent.futures.ThreadPoolExecutor() as executor:
      for spectral_density in executor.map(spectral_worker, graph_ref_list):
        sample_ref.append(spectral_density)
    with concurrent.futures.ThreadPoolExecutor() as executor:
      for spectral_density in executor.map(spectral_worker, graph_pred_list_remove_empty):
        sample_pred.append(spectral_density)

  else:
    for i in range(len(graph_ref_list)):
      spectral_temp = spectral_worker(graph_ref_list[i])
      sample_ref.append(spectral_temp)
    for i in range(len(graph_pred_list_remove_empty)):
      spectral_temp = spectral_worker(graph_pred_list_remove_empty[i])
      sample_pred.append(spectral_temp)

  if not kernel == "gaussian_tv":
    print("using gaussian_emd Kernel to compute degree MMD")
    mmd_dist = compute_mmd(sample_ref, sample_pred, kernel=gaussian_emd)
  else:
    mmd_dist = compute_mmd(sample_ref, sample_pred, kernel=gaussian_tv)

  elapsed = datetime.now() - prev
  if PRINT_TIME:
    print('Time computing degree mmd: ', elapsed)
  return mmd_dist

###############################################################################

def clustering_worker(param):
  G, bins = param
  clustering_coeffs_list = list(nx.clustering(G).values())
  hist, _ = np.histogram(
      clustering_coeffs_list, bins=bins, range=(0.0, 1.0), density=False)
  return hist


def clustering_stats(graph_ref_list,
                     graph_pred_list,
                     bins=100,
                     is_parallel=True,
                     kernel = "gaussian_tv"):
  sample_ref = []
  sample_pred = []
  graph_pred_list_remove_empty = [
      G for G in graph_pred_list if not G.number_of_nodes() == 0
  ]

  prev = datetime.now()
  if is_parallel:
    with concurrent.futures.ThreadPoolExecutor() as executor:
      for clustering_hist in executor.map(clustering_worker,
                                          [(G, bins) for G in graph_ref_list]):
        sample_ref.append(clustering_hist)
    with concurrent.futures.ThreadPoolExecutor() as executor:
      for clustering_hist in executor.map(
          clustering_worker, [(G, bins) for G in graph_pred_list_remove_empty]):
        sample_pred.append(clustering_hist)

  else:
    for i in range(len(graph_ref_list)):
      clustering_coeffs_list = list(nx.clustering(graph_ref_list[i]).values())
      hist, _ = np.histogram(
          clustering_coeffs_list, bins=bins, range=(0.0, 1.0), density=False)
      sample_ref.append(hist)

    for i in range(len(graph_pred_list_remove_empty)):
      clustering_coeffs_list = list(
          nx.clustering(graph_pred_list_remove_empty[i]).values())
      hist, _ = np.histogram(
          clustering_coeffs_list, bins=bins, range=(0.0, 1.0), density=False)
      sample_pred.append(hist)

  if not kernel == "gaussian_tv":
    print("using gaussian_emd Kernel to compute degree MMD")
    mmd_dist = compute_mmd(
      sample_ref,
      sample_pred,
      kernel=gaussian_emd,
      sigma=1.0 / 10,
      distance_scaling=bins)
  else:
    mmd_dist = compute_mmd(
      sample_ref,
      sample_pred,
      kernel=gaussian_tv,
      sigma=1.0 / 10)

  elapsed = datetime.now() - prev
  if PRINT_TIME:
    print('Time computing clustering mmd: ', elapsed)
  return mmd_dist


# maps motif/orbit name string to its corresponding list of indices from orca output
motif_to_indices = {
    '3path': [1, 2],
    '4cycle': [8],
}
COUNT_START_STR = 'orbit counts:'


def edge_list_reindexed(G):
  idx = 0
  id2idx = dict()
  for u in G.nodes():
    id2idx[str(u)] = idx
    idx += 1

  edges = []
  for (u, v) in G.edges():
    edges.append((id2idx[str(u)], id2idx[str(v)]))
  return edges


def simple_graph(graph):
  """Structural metrics describe undirected simple graphs; leave input untouched."""
  if graph.is_directed():
    raise ValueError('ORCA structural metrics require an undirected graph')
  result = nx.Graph(graph)
  result.remove_edges_from(nx.selfloop_edges(result))
  return result


def orca(graph):
  graph = simple_graph(graph)
  n = graph.number_of_nodes()
  if graph.number_of_edges() == 0:
    return np.zeros((n, 15), dtype=np.int64)
  executable = os.environ.get('HIGEN_ORCA', os.path.join(os.path.dirname(__file__), 'orca', 'orca.exe' if os.name == 'nt' else 'orca'))
  if not os.path.isfile(executable):
    raise FileNotFoundError(f'ORCA executable not found: {executable}')
  with tempfile.TemporaryDirectory(prefix='higen_orca_') as tmp_dir:
    tmp_fname = os.path.join(tmp_dir, 'graph.txt')
    with open(tmp_fname, 'w') as f:
      f.write(f'{n} {graph.number_of_edges()}\n')
      for u, v in edge_list_reindexed(graph):
        f.write(f'{u} {v}\n')
    result = sp.run([executable, 'node', '4', tmp_fname, 'std'], capture_output=True, text=True)
  if result.returncode != 0 or COUNT_START_STR not in result.stdout:
    raise RuntimeError(f'ORCA failed for n={n}, m={graph.number_of_edges()}, exit={result.returncode}: '
                       f'{result.stderr[-1500:]} {result.stdout[-1500:]}')
  rows = [line.split() for line in result.stdout.split(COUNT_START_STR, 1)[1].splitlines() if line.strip()]
  if len(rows) != n or any(len(row) != 15 for row in rows):
    raise RuntimeError(f'ORCA returned malformed counts: expected {n}x15, got {len(rows)} rows')
  try:
    counts = np.asarray([[int(v) for v in row] for row in rows], dtype=np.int64)
  except (ValueError, OverflowError) as exc:
    raise RuntimeError('ORCA returned invalid integer orbit counts') from exc
  if (counts < 0).any():
    raise RuntimeError('ORCA returned negative orbit counts')
  return counts


def motif_stats(graph_ref_list,
                graph_pred_list,
                motif_type='4cycle',
                ground_truth_match=None,
                bins=100):
  # graph motif counts (int for each graph)
  # normalized by graph size
  total_counts_ref = []
  total_counts_pred = []

  num_matches_ref = []
  num_matches_pred = []

  graph_pred_list_remove_empty = [
      G for G in graph_pred_list if not G.number_of_nodes() == 0
  ]
  indices = motif_to_indices[motif_type]
  for G in graph_ref_list:
    orbit_counts = orca(G)
    motif_counts = np.sum(orbit_counts[:, indices], axis=1)

    if ground_truth_match is not None:
      match_cnt = 0
      for elem in motif_counts:
        if elem == ground_truth_match:
          match_cnt += 1
      num_matches_ref.append(match_cnt / G.number_of_nodes())

    #hist, _ = np.histogram(
    #        motif_counts, bins=bins, density=False)
    motif_temp = np.sum(motif_counts) / G.number_of_nodes()
    total_counts_ref.append(motif_temp)

  for G in graph_pred_list_remove_empty:
    orbit_counts = orca(G)
    motif_counts = np.sum(orbit_counts[:, indices], axis=1)

    if ground_truth_match is not None:
      match_cnt = 0
      for elem in motif_counts:
        if elem == ground_truth_match:
          match_cnt += 1
      num_matches_pred.append(match_cnt / G.number_of_nodes())

    motif_temp = np.sum(motif_counts) / G.number_of_nodes()
    total_counts_pred.append(motif_temp)

  mmd_dist = compute_mmd(
      total_counts_ref, total_counts_pred, kernel=gaussian, is_hist=False)
  return mmd_dist


def orbit_stats_all(graph_ref_list, graph_pred_list, kernel="gaussian_tv"):
  graph_ref_list = [G.copy() for G in graph_ref_list if G is not None]
  graph_pred_list = [G.copy() for G in graph_pred_list if G is not None]
  for G_ in graph_ref_list:
    G_.remove_edges_from(nx.selfloop_edges(G_))
  graph_ref_list = [G_ for G_ in graph_ref_list if not G_ is None]

  for G_ in graph_pred_list:
    G_.remove_edges_from(nx.selfloop_edges(G_))
  graph_pred_list = [G_ for G_ in graph_pred_list if not G_ is None]

  total_counts_ref = []
  total_counts_pred = []

  graph_pred_list_remove_empty = [
      G for G in graph_pred_list if not G.number_of_nodes() == 0
  ]

  for G in graph_ref_list:
    orbit_counts = orca(G)
    orbit_counts_graph = np.sum(orbit_counts, axis=0) / G.number_of_nodes()
    total_counts_ref.append(orbit_counts_graph)

  for G in graph_pred_list_remove_empty:
    orbit_counts = orca(G)
    orbit_counts_graph = np.sum(orbit_counts, axis=0) / G.number_of_nodes()
    total_counts_pred.append(orbit_counts_graph)

  total_counts_ref = np.array(total_counts_ref)
  total_counts_pred = np.array(total_counts_pred)

  if not kernel == "gaussian_tv":
      print("using gaussian_emd Kernel to compute degree MMD")
      mmd_dist = compute_mmd(
          total_counts_ref,
          total_counts_pred,
          kernel=gaussian,
          is_hist=False,
          sigma=30.0)
  else:
      mmd_dist = compute_mmd(
          total_counts_ref,
          total_counts_pred,
          kernel=gaussian_tv,
          is_hist=False,
          sigma=30.0)
  return mmd_dist


def eval_acc_lobster_graph(G_list):
  G_list = [copy.deepcopy(gg) for gg in G_list]
  
  count = 0
  for gg in G_list:
    if is_lobster_graph(gg):
      count += 1

  return count / float(len(G_list))


def is_lobster_graph(G):
  """
    Check a given graph is a lobster graph or not

    Removing leaf nodes twice:

    lobster -> caterpillar -> path

  """
  ### Check if G is a tree
  if nx.is_tree(G):
    # import pdb; pdb.set_trace()
    ### Check if G is a path after removing leaves twice
    leaves = [n for n, d in G.degree() if d == 1]
    G.remove_nodes_from(leaves)

    leaves = [n for n, d in G.degree() if d == 1]
    G.remove_nodes_from(leaves)

    num_nodes = len(G.nodes())
    num_degree_one = [d for n, d in G.degree() if d == 1]
    num_degree_two = [d for n, d in G.degree() if d == 2]

    if sum(num_degree_one) == 2 and sum(num_degree_two) == 2 * (num_nodes - 2):
      return True
    elif sum(num_degree_one) == 0 and sum(num_degree_two) == 0:
      return True
    else:
      return False
  else:
    return False

