"""Leiden clustering on one platform, for comparison across operating systems.

  build-graphs  Preprocess each dataset and save its neighbour graph (run once, on Linux).
  cluster       Cluster every dataset on this platform and save the labels.

For each dataset, cluster runs Leiden (sc.tl.leiden, flavor="igraph") on three graphs:
  shared     the graph saved by build-graphs, so only the random stream can differ
  native     the graph computed on this platform
  native_r4  the same, with edge weights rounded to four decimals
and with two random sources:
  stock      Scanpy's own bridge to igraph (C long dependent)
  portable   PortableRNG, built on Python's random.Random
--emulate-windows replaces the stock stream with the Windows one (Linux and macOS only).
"""
import argparse, hashlib, inspect, json, platform, random, sys, time
from importlib.metadata import version

import numpy as np
import scipy.sparse as sp
import anndata as ad
import scanpy as sc
import scanpy._utils.random as R

sc.settings.n_jobs = 1
DATASETS = ("pbmc3k", "paul15", "pbmc68k_reduced")
RESOLUTIONS = (0.5, 1.0, 2.0)
LONG_BITS = np.iinfo(np.dtype("long")).bits
PKGS = ("scanpy", "anndata", "numpy", "scipy", "scikit-learn", "igraph", "leidenalg", "numba", "pynndescent")


# ---------------------------------------------------------------- data and graphs
def preprocess(name):
    if name == "pbmc3k":
        a = sc.datasets.pbmc3k()
        sc.pp.filter_cells(a, min_genes=200)
        sc.pp.filter_genes(a, min_cells=3)
    elif name == "paul15":
        a = sc.datasets.paul15()
        a.X = a.X.astype(np.float32)
        sc.pp.filter_genes(a, min_cells=3)
    elif name == "pbmc68k_reduced":
        a = sc.datasets.pbmc68k_reduced()      # shipped with Scanpy, already scaled
    else:
        raise ValueError(name)
    if name != "pbmc68k_reduced":
        sc.pp.normalize_total(a, target_sum=1e4)
        sc.pp.log1p(a)
        sc.pp.highly_variable_genes(a, n_top_genes=2000, subset=True)
        sc.pp.scale(a, max_value=10)
    sc.pp.pca(a, n_comps=50, random_state=0)
    sc.pp.neighbors(a, n_neighbors=15, use_rep="X_pca", random_state=0, transformer="sklearn")
    return a


def graph_of(a, decimals=None):
    g = a.obsp["connectivities"].tocsr().astype(np.float64)
    g.sort_indices()
    if decimals is not None:
        g.data = np.round(g.data, decimals)
        g.eliminate_zeros()
    return g


def digest(*arrays):
    h = hashlib.sha256()
    for x in arrays:
        x = np.ascontiguousarray(x)
        h.update(str(x.dtype.str).encode() + str(x.shape).encode())
        h.update(x.astype(x.dtype.newbyteorder("<")).tobytes())
    return h.hexdigest()


def graph_digest(g):
    return digest(g.indptr.astype(np.int64), g.indices.astype(np.int64), g.data)


# ---------------------------------------------------------------- random sources
class PortableRNG:
    """Same stream on every platform (Python's Mersenne Twister)."""
    def __init__(self, seed): self._r = random.Random(seed)
    def getrandbits(self, k): return self._r.getrandbits(k)
    def randint(self, a, b): return self._r.randint(a, b)
    def random(self): return self._r.random()
    def gauss(self, mu, sigma): return self._r.gauss(mu, sigma)


def _legacy_state(bridge):
    r = bridge._rng
    return r if isinstance(r, np.random.RandomState) else r.state


def _windows_getrandbits(self, k):
    # tomaxint() with a 32-bit C long: one Mersenne Twister word, shifted right by one bit
    return (int(_legacy_state(self)._bit_generator.random_raw()) >> 1) & ((1 << k) - 1)


def leiden_stock(g, res, seed, emulate_windows=False):
    a = ad.AnnData(np.zeros((g.shape[0], 1), dtype=np.float32))
    a.obsp["connectivities"] = g
    a.uns["neighbors"] = {"connectivities_key": "connectivities", "params": {"method": "umap"}}
    orig = R._RNGIgraph.getrandbits
    if emulate_windows:
        R._RNGIgraph.getrandbits = _windows_getrandbits
    try:
        sc.tl.leiden(a, flavor="igraph", n_iterations=2, directed=False,
                     random_state=seed, resolution=res, out="obs.l")
    finally:
        R._RNGIgraph.getrandbits = orig
    return a.obs["l"].astype(int).to_numpy().astype(np.int32)


def leiden_portable(g, res, seed):
    import igraph as ig
    src, dst = g.nonzero()
    gr = ig.Graph(directed=False)
    gr.add_vertices(g.shape[0])
    gr.add_edges(list(zip(src.tolist(), dst.tolist())))
    gr.es["weight"] = np.asarray(g[src, dst]).ravel()
    ig.set_random_number_generator(PortableRNG(seed))
    try:
        part = gr.community_leiden(objective_function="modularity", weights="weight",
                                   resolution=res, n_iterations=2)
    finally:
        ig.set_random_number_generator(random)
    return np.asarray(part.membership, dtype=np.int32)


# ---------------------------------------------------------------- commands
def platform_meta(tag):
    return {"tag": tag, "system": platform.system(), "release": platform.release(),
            "machine": platform.machine(), "python": platform.python_version(),
            "c_long_bits": LONG_BITS,
            "tomaxint_seed0": int(np.random.RandomState(0).tomaxint()),
            "versions": {p: version(p) for p in PKGS},
            # True once Scanpy contains scverse/scanpy#4618 (C long independent igraph RNG)
            "scanpy_igraph_rng_fix": 'np.iinfo("long")' in inspect.getsource(R._RNGIgraph)}


def build_graphs(args):
    out = {}
    for name in args.datasets:
        g = graph_of(preprocess(name))
        out[f"{name}|indptr"], out[f"{name}|indices"], out[f"{name}|data"] = g.indptr, g.indices, g.data
        out[f"{name}|shape"] = np.array(g.shape)
        print(f"{name}: {g.shape[0]} cells, {g.nnz} edges, sha256 {graph_digest(g)[:16]}", flush=True)
    np.savez_compressed(args.out, **out)


def load_shared(path, name):
    z = np.load(path)
    return sp.csr_matrix((z[f"{name}|data"], z[f"{name}|indices"], z[f"{name}|indptr"]),
                         shape=tuple(z[f"{name}|shape"]))


def cluster(args):
    meta = platform_meta(args.tag)
    if args.emulate_windows and LONG_BITS != 64:
        sys.exit("--emulate-windows needs a 64-bit C long")
    meta["emulated_windows_stream"] = bool(args.emulate_windows)
    print(json.dumps(meta), flush=True)
    labels, meta["datasets"] = {}, {}
    t0 = time.time()
    for name in args.datasets:
        graphs = {"shared": load_shared(args.graphs, name)}
        info = {"shared_sha256": graph_digest(graphs["shared"])}
        if "native" in args.variants or "native_r4" in args.variants:
            a = preprocess(name)
            graphs["native"], graphs["native_r4"] = graph_of(a), graph_of(a, 4)
            info.update(cells=int(a.n_obs), pca_sha256=digest(a.obsm["X_pca"].astype(np.float64)),
                        native_sha256=graph_digest(graphs["native"]),
                        native_r4_sha256=graph_digest(graphs["native_r4"]))
        meta["datasets"][name] = info
        for variant in args.variants:
            g = graphs[variant]
            for rng in args.rngs:
                for res in RESOLUTIONS:
                    for seed in range(args.seeds):
                        if rng == "stock":
                            lab = leiden_stock(g, res, seed, args.emulate_windows)
                        else:
                            lab = leiden_portable(g, res, seed)
                        labels[f"{name}|{variant}|{rng}|{res}|{seed}"] = lab
            print(f"{name} {variant} done at {time.time() - t0:.0f} s", flush=True)
    meta["seconds"] = round(time.time() - t0, 1)
    np.savez_compressed(args.out, meta=np.array(json.dumps(meta)), **labels)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    b = s.add_parser("build-graphs")
    b.add_argument("--out", default="graphs.npz")
    b.add_argument("--datasets", nargs="+", default=list(DATASETS))
    c = s.add_parser("cluster")
    c.add_argument("--graphs", default="graphs.npz")
    c.add_argument("--out", required=True)
    c.add_argument("--tag", required=True, help="name for this platform in the comparison")
    c.add_argument("--datasets", nargs="+", default=list(DATASETS))
    c.add_argument("--variants", nargs="+", default=["shared", "native", "native_r4"],
                   choices=["shared", "native", "native_r4"])
    c.add_argument("--rngs", nargs="+", default=["stock", "portable"], choices=["stock", "portable"])
    c.add_argument("--seeds", type=int, default=30)
    c.add_argument("--emulate-windows", action="store_true")
    a = p.parse_args()
    build_graphs(a) if a.cmd == "build-graphs" else cluster(a)


if __name__ == "__main__":
    main()
