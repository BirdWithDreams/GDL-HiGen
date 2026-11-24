"""Score frozen HiGen checkpoint samples against the 40-graph SBM test split."""

import csv
import hashlib
import importlib.util
import io
import json
import lzma
import pickle
import sys
import tarfile
from pathlib import Path

import networkx as nx
import numpy as np

sys.path.insert(0, str(Path.cwd()))
from utils.sbm_monitor import METRICS, MMDReference, graph_features, graphs_from_files


OUTPUT = Path(__file__).resolve().parent
DATASET = Path("data/paper_candidates/SBM")
TEST_ROOT = DATASET / "model_higen_test_BFSDC_precompute"
TRAIN_ROOT = DATASET / "model_higen_train_BFSDC_precompute"
SAMPLE_COUNT = 40
POOL_COUNT = 96
SEED = 73651


def graph_id(path):
    with path.open("rb") as file:
        return pickle.load(file)[0].leaf_graph().id


def check_graphs(graphs, count):
    assert len(graphs) == count
    assert all(len(graph) > 0 and graph.number_of_edges() > 0 for graph in graphs)
    assert all(nx.number_of_selfloops(graph) == 0 for graph in graphs)


def read_archive(archive, name):
    member = archive.getmember(name)
    assert member.isfile()
    with archive.extractfile(member) as payload:
        with lzma.open(io.BytesIO(payload.read())) as file:
            graphs = [hierarchy[-1] for hierarchy in pickle.load(file)]
    check_graphs(graphs, POOL_COUNT)
    return graphs


def score_draws(reference, pool, draws):
    features = graph_features([pool[index] for index in draws.ravel()])
    samples = []
    for start in range(0, len(draws.ravel()), SAMPLE_COUNT):
        sample = {key:values[start:start+SAMPLE_COUNT] for key,values in features.items()}
        scores, _ = reference.compare(sample)
        samples.append(scores)
    result = {key:float(np.mean([row[key] for row in samples])) for key in METRICS}
    return {"mean":result,"draws":samples}


def check_released_estimator(reference, graphs):
    spec = importlib.util.spec_from_file_location("released_dist_helper", OUTPUT/"utils_dist_helper.py")
    released = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(released)

    class NumpyCompatibility:
        def __getattr__(self, name):
            return float if name == "float" else getattr(np, name)

    released.np = NumpyCompatibility()
    features = graph_features(graphs)
    measured, _ = reference.compare(features)
    errors = {}
    for metric, bandwidth in METRICS.items():
        expected = released.compute_mmd(
            reference.features[metric], features[metric], released.gaussian_tv,
            is_hist=metric != "mmd_4orbits", is_parallel=False, sigma=bandwidth,
        )
        errors[metric] = abs(measured[metric] - expected)
    assert max(errors.values()) < 1e-12, errors
    return errors


def main():
    plan = json.loads((OUTPUT/"selection-before-test.json").read_text())
    test_paths = sorted(TEST_ROOT.glob("*.p"))
    train_paths = sorted(TRAIN_ROOT.glob("*.p"))
    assert len(test_paths) == SAMPLE_COUNT and len(train_paths) == 128
    assert {path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in test_paths} == plan["test_files"]
    test_ids = {graph_id(path) for path in test_paths}
    train_ids = {graph_id(path) for path in train_paths}
    assert len(test_ids) == SAMPLE_COUNT and len(train_ids) == 128 and test_ids.isdisjoint(train_ids)

    test = graphs_from_files(test_paths)
    train = graphs_from_files(train_paths)
    check_graphs(test, SAMPLE_COUNT)
    check_graphs(train, 128)
    reference = MMDReference(test)
    generated_draws = np.random.default_rng(SEED).permutation(POOL_COUNT)[:80].reshape(2, SAMPLE_COUNT)
    real_draws = np.random.default_rng(SEED).permutation(len(train))[:80].reshape(2, SAMPLE_COUNT)
    baseline = score_draws(reference, train, real_draws)
    verification = {"real_draw":check_released_estimator(reference, [train[index] for index in real_draws[0]])}

    scores = {}
    with tarfile.open(OUTPUT/"selected-generated-graphs.tar", "r") as archive:
        for name in sorted({row["generated"] for picks in plan["picks"].values() for row in picks.values()}):
            graphs = read_archive(archive, name)
            if "generated_draw" not in verification:
                verification["generated_draw"] = check_released_estimator(
                    reference, [graphs[index] for index in generated_draws[0]],
                )
            scores[name] = score_draws(reference, graphs, generated_draws)
            print(name, {key:round(1000*value,3) for key,value in scores[name]["mean"].items()}, flush=True)

    result = {"snapshot_utc":plan["utc"],"reference_count":SAMPLE_COUNT,"generated_count_per_draw":SAMPLE_COUNT,
              "saved_pool_count":POOL_COUNT,"seed":SEED,"generated_indices":generated_draws.tolist(),
              "real_indices":real_draws.tolist(),"estimator_absolute_error":verification,
              "baseline":baseline,"runs":{}}
    rows = []
    for run,picks in plan["picks"].items():
        result["runs"][run] = {}
        for policy,choice in picks.items():
            evaluated = {**choice, **scores[choice["generated"]]}
            result["runs"][run][policy] = evaluated
            rows.append({"run":run,"policy":policy,"phase":choice["phase"],"step":choice["step"],
                         **{f"{key}_x1000":1000*value for key,value in evaluated["mean"].items()}})
    (OUTPUT/"test-scores-40x40.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    with (OUTPUT/"test-scores-40x40.csv").open("w",encoding="utf-8",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Scored all checkpoints. Released estimator absolute error:", verification,flush=True)


if __name__ == "__main__":
    main()
